```bash
nix develop --command bash -c "cargo build --release && ./target/release/zeta-cuda-analyzer"
```

tmux new-session -d -s zeta_analyzer '
  cd /home/ilya/zexpl && \
  LD_LIBRARY_PATH="/run/opengl-driver/lib:$LD_LIBRARY_PATH" \
  ./target/release/zeta-cuda-analyzer 2>&1 | tee -a /home/ilya/zexpl/analyzer.log
'

tmux attach -t zeta_analyzer