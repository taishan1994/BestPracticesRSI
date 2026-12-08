# Weight and runtime preparation checkpoint

Recorded from server compute-a.invalid at 2026-12-07 09:11 UTC. The ModelScope snapshot completed with exit code 0 at pinned revision f44e3a280472df559d027095c04e95f03bdd8657. All 33 indexed shards are present; safetensors.safe_open validated all 64,361 header keys against the index exactly. The model is available through /home/redacted1/pro6000_qwen3_35b_a3b/models/Qwen4-35B-A3B-FP8, a project symlink to /data. GPU 0 remains idle.

The official Docker Hub Qwen4 image is still downloading; the tag is not available yet. Containerd has 3 active layer blobs totaling 8,867,333,559 bytes. At this checkpoint it has received 3,823,569,056 bytes, leaving 5,043,764,503 bytes. The last ~13-minute window averaged about 0.59 MB/s (about 2.4 hours for the remainder); the since-start average is about 0.42 MB/s (about 3.35 hours). A practical estimate is about 2.5–3.5 hours if the rate remains similar; this is not guaranteed. Docker root has about 300 GiB free.

The baseline matrix script is prepared under configs/run-baseline-matrix.sh. RSI dashboard attempt 03 records that script and the image-pull stage; the official dashboard check on the experiment data returned 1 project, 3 iterations, warnings=[]. No local inference or quality measurements have been run.

## Mirror and active-pull check — 2026-12-07 09:30 UTC

The target Docker daemon lists three registry mirrors: `docker.mirrors.ustc.edu.cn`, `hub-mirror.c.163.com`, and `mirror.baidubce.com`. Read-only DNS checks from the target login shell could not resolve any of those three names, while `registry-1.docker.io` resolved successfully. The official Hub pull was therefore left running; no daemon configuration was changed. The actual Hub distribution connections were active, but this shell could not attribute per-socket bytes to the pull with certainty, so no new exact byte count or ETA is claimed.

At 09:27:47 UTC, Docker pull PID 1155640 was still active and the `qwen4` image tag was not yet inspectable. GPU 0 remained 97,344 MiB free at 0% utilization. The pull is being monitored in the foreground SSH tool session; verify the immutable RepoDigest after it exits.


## 2026-12-07 09:49 UTC

The correct active content store is under /var/lib/containerd. Two unfinished blobs total 7,518,966,605 bytes, of which 3,615,462,412 are present. The remaining 3,903,504,193 bytes correspond to approximately 2.2 hours at the 09:11–09:48 average of 0.49 MB/s. Both file counters remained flat between 09:48:26 and 09:48:56 UTC, so this estimate is conditional on traffic resuming at the earlier pace. The Docker pull and deployment waiter were both live at 09:49 UTC.

## 2026-12-07 09:52 UTC

Docker Hub failed with a TCP read timeout. The prior pull and waiter exited. From the target server, authenticated 1 MiB ranges from the current DaoCloud prefix endpoint returned HTTP 206 for both remaining layers. The registry responses for the official tag and the mirror's immutable digest had byte-identical manifest bodies. The matching manifest is sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286. Both responses are archived under runs/mirror-verification on the target.

The detached job PID 1186394 now pulls that digest from DaoCloud and invokes the GPU 0 deployment chain on success. It reused cached layers and at least one unfinished layer continued from its earlier byte count. The short range probes do not estimate sustained transfer speed. At 09:52:51 UTC, 3,901,846,789 bytes remained and the final tag was still pending.

At 09:53:30 UTC, 4,091,076,168 of 7,518,966,605 bytes were present in the two unfinished layers. The increase since 09:52:51 was 473,956,352 bytes over 39 seconds, or about 12.2 MB/s. The remaining 3,427,890,437 bytes would take about 4.7 minutes at that short-window rate, plus extraction and tagging.
