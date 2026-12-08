# ProtoFold

Protein folding app in Python and Three.js. Supports 2D lattice and 3D off-lattice folding with a few search algorithms and a live 3D viewer.

![preview](reports/preview.png)

To run it locally:

```
python server.py
```

Then open http://127.0.0.1:8765 in your browser.

Some test plots comparing the algorithms across sequence lengths:

![energy](reports/energy_vs_length.png)

![runtime](reports/runtime_vs_length.png)
