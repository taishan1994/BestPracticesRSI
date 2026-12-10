set -eu
r="$HOME/rsi-pro6000-kld"; out="$r/$1"
cp "$r/source-r179/profile_full_decode.py" "$out/bench/"
exec 9>"$r/gpu0.lock"; flock -w 600 9
gpu=GPU-a1f23cd9-9604-f48a-76dd-a6721a7d568c
nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 > 50 {exit 1}'
test -z "$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)"
sha256sum "$out/cooperative_decode.so" > "$out/binary-sha256.txt"
docker run --rm --network none --gpus "device=$gpu" --cpus 4 --ipc private \
 --mount "type=bind,src=$out,dst=/out" --tmpfs /tmp:rw,mode=1777,size=512m \
 --user "$(id -u):$(id -g)" --env HOME=/tmp --env OMP_NUM_THREADS=4 --env MKL_NUM_THREADS=4 \
 --env KLD_FULL_LIBRARY=/out/cooperative_decode.so --env KLD_BLOCKS_PER_SM=3 --env PYTHONUNBUFFERED=1 \
 --entrypoint sh sha256:20618b6ff90b1301bd526e6759c22ddb5b35c363df6de15f2646ac9161978a57 -c \
 'mkdir -p /out/nsys-tmp; export TMPDIR=/out/nsys-tmp; cd /out/bench; nsys profile --sample=none --cpuctxsw=none -t cuda -c cudaProfilerApi --capture-range-end=stop --force-overwrite=true -o /out/launches python3 profile_full_decode.py --frozen-windows; nsys stats --report cuda_gpu_kern_sum,cuda_gpu_trace --format csv /out/launches.nsys-rep' > "$out/profile.log" 2>&1
tail -10 "$out/profile.log"