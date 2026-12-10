from pathlib import Path
path=Path('final-validation')
original=(path/'prepare_cache_control.py').read_text()
old = "    output.write_text(original.replace(marker, insertion), encoding=\"utf-8\")"
new = """    replay = original.replace(marker, insertion)
    ending = '        t0 = time.perf_counter()\\n        _run(model, cfg, ctx, steps, seed, ref)\\n        best = min(best, time.perf_counter() - t0)\\n'
    measured = '''        wall_start = time.time_ns()
        t0 = time.perf_counter()
        _run(model, cfg, ctx, steps, seed, ref)
        duration = time.perf_counter() - t0
        wall_end = time.time_ns()
        best = min(best, duration)
        print(f"KLD_INTERVAL {sys.argv[2]} {ctx} {wall_start} {wall_end} {duration:.9f}",
              file=sys.stderr, flush=True)
'''
    if replay.count(ending) != 1:
        raise ValueError("timing loop changed")
    output.write_text(replay.replace(ending, measured), encoding="utf-8")"""
if original.count(old)!=1:
    raise ValueError("generator changed")
(path/'prepare_clock_observer.py').write_text(original.replace(old,new))
runner=(path/'run_final.sh').read_text()
runner=runner.replace('exec 9>gpu0.lock\nflock -w 600 9\n','')
runner=runner.replace('parents=(r184 r223 r223 r184 r184 r223 r223 r184 r184 r223)','parents=(r184)')
runner=runner.replace('239+index','250+index').replace('prepare_cache_control.py','prepare_clock_observer.py')
runner=runner.replace('--env HOME=/tmp --env OMP_NUM_THREADS=4','--env "CUDA_VISIBLE_DEVICES=$gpu" --env HOME=/tmp --env OMP_NUM_THREADS=4')
runner=runner.replace('cache_control=l2-sweep-before-each-timed-window','cache_control=l2-sweep-before-each-timed-window\\nclock_control=unchanged-observe-only')
(path/'run_clock_observed.sh').write_text(runner)