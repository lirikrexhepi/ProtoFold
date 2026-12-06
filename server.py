"""Local HTTP API and static web server for the Protein Folding Studio."""

import json
import os
import sys
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List

# Ensure src/ is importable when running `python server.py` directly
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(BASE_DIR, "src")
WEB_DIR = os.path.join(BASE_DIR, "web")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from protein_fold.ai_model import get_trained_model
from protein_fold.biology import AA_BY_CODE, AMINO_ACIDS, pair_interaction, validate_sequence
from protein_fold.energy import evaluate_energy
from protein_fold.lattice import canonical_key, center_coords
from protein_fold.offlattice import make_offlattice_bundle, offlattice_signature
from protein_fold.router import choose_strategy, compare_all_algorithms, solve_auto, solve_by_id
from protein_fold.solvers.beam_search import solve_beam_search
from protein_fold.solvers.fragment_descent import solve_fragment_descent
from protein_fold.solvers.genetic import solve_genetic_algorithm
from protein_fold.solvers.simulated_annealing import solve_simulated_annealing


def _estimate_target_energy(seq: str, dim: int, mode: str) -> float:
    """Realistic reference energy target calibrated for 2D lattice and 3D biophysical force field."""
    n = len(seq)
    if n < 3:
        return 0.0

    if dim == 2:
        avg_deg = 0.78
        total = 0.0
        for i in range(n):
            best_w = 0.0
            for j in range(n):
                if abs(i - j) > 1 and (i - j) % 2 == 1:
                    w = pair_interaction(seq[i], seq[j], mode=mode)
                    if w < best_w:
                        best_w = w
            total += 0.5 * avg_deg * best_w
        return round(min(-0.5, total), 2)

    # 3D off-lattice: MJ-1996 SC contacts + cooperative backbone H-bonds + electrostatics
    non_pro = sum(1 for c in seq[3:] if c != "P")
    hbond_est = -0.75 * non_pro
    contact_est = 0.0
    for i in range(n):
        best_w = 0.0
        for j in range(n):
            if abs(i - j) >= 3:
                w = pair_interaction(seq[i], seq[j], mode=mode)
                if w < best_w:
                    best_w = w
        contact_est += 0.5 * 2.2 * 0.90 * best_w
    return round(min(-1.5, hbond_est + contact_est), 2)


PRESETS = [
    {"id": "villin", "label": "Villin Headpiece (35 aa · 3-Helix)", "seq": "LSDEDFKAVFGMTRSAFANLPLWKQQNLKKEKGLF"},
    {"id": "protg", "label": "Protein G B1 (38 aa · α/β Domain)", "seq": "MTYKLILNGKTLKGETTTEAVDAATAEKVFKQYANDNG"},
    {"id": "ubiquitin", "label": "Ubiquitin Core (46 aa · α/β Fold)", "seq": "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFA"},
    {"id": "trpcage", "label": "Trp-cage (20 aa · Mini-Protein)", "seq": "NLYIQWLKDGGPSSGRPPPS"},
    {"id": "helix", "label": "Amphipathic Helix (20 aa)", "seq": "AELAKLFKQLIEALKKLFGA"},
    {"id": "balanced", "label": "Balanced Core (14 aa)", "seq": "AILVFWKEDNSTQR"},
    {"id": "chignolin", "label": "Chignolin (10 aa · Mini Hairpin)", "seq": "GYDPETGTWG"},
]

class StudioHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, directory=WEB_DIR, **kwargs)

    def log_message(self, format: str, *args: Any) -> None:
        pass

    def _send_json(self, payload: Dict[str, Any], status: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:
        if self.path == "/api/meta":
            self._send_json({
                "amino_acids": [
                    {
                        "code": aa.code,
                        "short": aa.short,
                        "name": aa.name,
                        "trait": aa.trait,
                        "charge": aa.charge,
                    }
                    for aa in AMINO_ACIDS
                ],
                "presets": PRESETS,
            })
            return
        if self.path == "/" or self.path == "":
            self.path = "/index.html"
        super().do_GET()

    def do_POST(self) -> None:
        try:
            data = self._read_json()
            seq = validate_sequence(data.get("sequence", ""))
            dim = int(data.get("dim", 3))
            mode = str(data.get("mode", "mj"))
            budget = 60.0  # solvers are deterministic; the clock is only a safety net

            if self.path == "/api/analyze":
                plan = choose_strategy(seq, dim=dim)
                self._send_json({
                    "sequence": seq,
                    "strategy_id": plan.strategy_id,
                    "label": plan.label,
                    "reason": plan.reason,
                    "profile": plan.profile,
                })
                return

            if self.path == "/api/fold":
                strategy = str(data.get("strategy", "auto"))
                candidates: List[Dict[str, Any]] = []

                def _pack_res(res: Any, label_override: str = "") -> Dict[str, Any]:
                    good_c = sum(1 for c in res.energy.contacts if c[2] < 0)
                    entry: Dict[str, Any] = {
                        "score": round(res.energy.total, 2),
                        "coords": [list(p) for p in res.best_coords],
                        "label": label_override or res.algorithm,
                        "time_sec": round(res.runtime_sec, 3),
                        "peak_memory_kb": round(res.peak_memory_kb, 1),
                        "states_explored": res.states_explored,
                        "contacts": good_c,
                    }
                    if res.backbone is not None:
                        entry["backbone"] = res.backbone
                        entry["secondary_structure"] = res.secondary_structure
                        entry["hbonds"] = [[int(a), int(b)] for (a, b) in res.hbonds]
                    if res.quality is not None:
                        entry["quality"] = res.quality
                    if "stages" in res.extra:
                        entry["stages"] = res.extra["stages"]
                    return entry

                run_all = bool(data.get("all"))
                if strategy == "auto" and run_all:
                    payload = None
                    for aid in ("fragment_descent", "hybrid", "ga", "sa", "beam_ai"):
                        r_c = solve_by_id(aid, seq, dim=dim, mode=mode, time_budget=budget)
                        if payload is None:
                            payload = r_c.to_dict()
                        if r_c.energy.collisions == 0:
                            candidates.append(_pack_res(r_c))
                else:
                    if strategy == "auto":
                        _plan, res = solve_auto(seq, dim=dim, mode=mode, time_budget=budget)
                    else:
                        res = solve_by_id(strategy, seq, dim=dim, mode=mode, time_budget=budget)
                    payload = res.to_dict()
                    candidates.append(_pack_res(res))

                payload['target_energy'] = _estimate_target_energy(seq, dim=dim, mode=mode)
                self._send_json(payload)
                return
            self._send_json({'error': 'Not found'}, status=HTTPStatus.NOT_FOUND)
        except Exception as exc:
            self._send_json({'error': str(exc)}, status=HTTPStatus.BAD_REQUEST)

def main() -> None:
    port = int(os.environ.get("PORT", "8765"))
    get_trained_model()
    server = ThreadingHTTPServer(("127.0.0.1", port), StudioHandler)
    print(f"Protein Folding Studio running at http://127.0.0.1:{port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
