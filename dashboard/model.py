"""Project records -> dashboard view. Standard library only; never executes runs."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import subprocess
import tempfile
from datetime import datetime, timezone
from functools import cache, partial
from pathlib import Path

METRICS = {
    "latency_ms": {"label": "算子延迟", "unit": "ms", "direction": "lower"},
    "achieved_tflops": {"label": "算子实测算力", "unit": "TFLOPS", "direction": "higher"},
    "roofline_fraction_percent": {"label": "Roofline 达成率", "unit": "%", "direction": "higher", "maximum": 100},
    "roofline_geomean_percent": {"label": "全形状 Roofline 几何均值", "unit": "%", "direction": "higher", "maximum": 100},
    "throughput_tok_s": {"label": "吞吐（来源口径）", "unit": "tok/s", "direction": "higher"},
    "input_tok_s_per_gpu": {"label": "每卡输入吞吐", "unit": "tok/s/GPU", "direction": "higher"},
    "output_tok_s_per_gpu": {"label": "每卡输出吞吐", "unit": "tok/s/GPU", "direction": "higher"},
    "ttft_ms": {"label": "TTFT", "unit": "ms", "direction": "lower"},
    "tpot_ms": {"label": "TPOT", "unit": "ms/token", "direction": "lower"},
    "itl_ms": {"label": "ITL", "unit": "ms", "direction": "lower"},
    "accuracy_pct": {"label": "原生准确率", "unit": "%", "direction": "higher", "maximum": 100},
    "relative_speedup": {"label": "几何平均加速比", "unit": "×", "direction": "higher"},
}
STATUSES = {"baseline", "planned", "running", "observed", "confirmed", "inconclusive", "not_promoted", "failed", "cancelled"}
FRAMEWORK_PATHS = ["framework.md", "README.md", "OptimizationRSI", "core", "policies", "skills", "dashboard"]
MAX_DOCUMENT_BYTES = 120_000


def within(root: Path, relative: str) -> Path:
    return _within_resolved(root.resolve(), relative)


def _within_resolved(root: Path, relative: str) -> Path:
    if not isinstance(relative, str) or not relative or "\\" in relative:
        raise ValueError("路径必须为仓库内的相对 POSIX 路径")
    path = (root / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(root):
        raise ValueError("路径不能越出仓库")
    return path


def read_json(path: Path):
    # Concurrent writes are handled by callers, not silently turned into valid data.
    return json.loads(path.read_text(encoding="utf-8-sig"), parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))


def timestamp(value):
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (TypeError, ValueError, AttributeError):
        raise ValueError("recorded_at 必须是含时区的 ISO 时间") from None
    if parsed.tzinfo is None:
        raise ValueError("recorded_at 必须包含时区")


def validate_record(record: dict, kind: str, root: Path, *, resolve_ref=None):
    if resolve_ref is None:
        resolve_ref = partial(_within_resolved, root.resolve())
    if not isinstance(record, dict) or record.get("schema_version") != 1:
        raise ValueError("schema_version 必须为 1")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", str(record.get("id", ""))):
        raise ValueError("id 必须为 1–96 位字母、数字、点、下划线或连字符")
    if not isinstance(record.get("title"), str) or not record["title"].strip():
        raise ValueError("title 不能为空")
    timestamp(record.get("recorded_at"))
    project = record.get("project")
    if project is not None:
        path = resolve_ref(project)
        if not project.startswith("projects/") or not path.is_dir():
            raise ValueError("project 必须指向现有项目目录")
    refs = record.get("evidence", [])
    if not isinstance(refs, list):
        raise ValueError("evidence 必须为仓库相对路径数组")
    for ref in refs:
        if not resolve_ref(ref).is_file():
            raise ValueError(f"证据文件不存在: {ref}")
    for field in ("knowledge_refs", "change_refs"):
        if not isinstance(record.get(field, []), list) or not all(isinstance(v, str) for v in record.get(field, [])):
            raise ValueError(f"{field} 必须为字符串数组")
    if kind == "iteration":
        if not project or not isinstance(record.get("round"), int) or isinstance(record["round"], bool) or record["round"] < 0:
            raise ValueError("iteration 需要 project 和非负整数 round")
        if record.get("status") not in STATUSES:
            raise ValueError("未知 status")
        if record["status"] == "confirmed" and (not refs or not isinstance(record.get("decision"), str) or not record["decision"].strip()):
            raise ValueError("confirmed 记录需要证据文件与明确 decision；页面不执行自动门禁")
        if not isinstance(record.get("workload"), str) or not record["workload"].strip():
            raise ValueError("workload 不能为空")
        uses = record.get("knowledge_uses", [])
        if not isinstance(uses, list):
            raise ValueError("knowledge_uses 必须为数组")
        used_refs = set()
        for use in uses:
            if (not isinstance(use, dict) or not isinstance(use.get("ref"), str)
                    or not use["ref"].endswith(".md") or not isinstance(use.get("usage"), str)
                    or not use["usage"].strip()):
                raise ValueError("knowledge_uses 需要知识文档路径 ref 和具体用法 usage")
            resolve_ref(use["ref"])
            if use["ref"] in used_refs:
                raise ValueError(f"同一轮次重复登记知识使用: {use['ref']}")
            used_refs.add(use["ref"])
        metrics = record.get("metrics", {})
        if not isinstance(metrics, dict):
            raise ValueError("metrics 必须为对象")
        for name, value in metrics.items():
            if name not in METRICS:
                raise ValueError(f"未知指标: {name}")
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0):
                raise ValueError(f"指标必须为非负有限数字或 null: {name}")
            maximum = METRICS[name].get("maximum")
            if value is not None and maximum is not None and value > maximum:
                raise ValueError(f"指标超过上限 {maximum}: {name}")
        for field in ("comparison_key", "baseline_id"):
            if record.get(field) is not None and not isinstance(record[field], str):
                raise ValueError(f"{field} 必须为字符串或 null")
        if not isinstance(record.get("stages", []), list): raise ValueError("stages 必须为数组")
        for stage in record.get("stages", []):
            if not isinstance(stage, dict) or not isinstance(stage.get("name"), str) or stage.get("status") not in STATUSES | {"completed", "skipped"}:
                raise ValueError("stage 需要 name 与有效 status")
            for name in ("started_at", "finished_at"):
                if stage.get(name): timestamp(stage[name])
            if stage.get("started_at") and stage.get("finished_at") and datetime.fromisoformat(stage["finished_at"].replace("Z", "+00:00")) < datetime.fromisoformat(stage["started_at"].replace("Z", "+00:00")):
                raise ValueError("阶段结束时间早于开始时间")
    elif kind == "change":
        frameworks = record.get("frameworks", [])
        if not isinstance(frameworks, list) or not all(isinstance(v, str) and v.strip() for v in frameworks):
            raise ValueError("frameworks 必须为非空名称字符串数组")
        source_project = record.get("source_project")
        if source_project is not None and (not isinstance(source_project, str) or not source_project.startswith("projects/") or not within(root, source_project).is_dir()):
            raise ValueError("source_project 必须指向现有项目目录")
        if record.get("status") not in {"proposed", "implemented", "validated", "reverted"}:
            raise ValueError("change.status 必须为 proposed/implemented/validated/reverted")
        if not isinstance(record.get("files", []), list): raise ValueError("files 必须为数组")
        for path in record.get("files", []): resolve_ref(path)
    else:
        raise ValueError("记录类型只支持 iteration/change")


def git(root: Path, *args):
    try:
        result = subprocess.run(["git", "-C", str(root), *args], capture_output=True, encoding="utf-8", errors="replace", timeout=8)
        return result.stdout if result.returncode == 0 else ""
    except (OSError, subprocess.TimeoutExpired):
        return ""


def snapshot(root: Path):
    root = root.resolve()
    data = {"schema_version": 1, "projects": [], "iterations": [], "knowledge": [], "changes": [],
            "commits": [], "working_tree": [], "warnings": [], "documents": {}, "metrics": METRICS}

    def relative(path): return path.relative_to(root).as_posix()

    resolve_ref = cache(partial(_within_resolved, root))

    @cache
    def document(ref):
        try:
            path = resolve_ref(ref)
            if not path.is_file(): return {"path": ref, "available": False}
            if path.suffix.lower() not in {".md", ".txt", ".log", ".csv", ".json", ".yaml", ".yml", ".py", ".html", ".js", ".css", ".cu", ".cuh", ".sha", ".sha256", ".rc", ".diff", ".err"}:
                return {"path": ref, "available": False}
            raw = path.read_bytes()
            if len(raw) > MAX_DOCUMENT_BYTES:
                # Avoid cutting multibyte text; preview is explicitly marked.
                text = raw[:MAX_DOCUMENT_BYTES].decode("utf-8-sig", errors="replace")
            else: text = raw.decode("utf-8-sig")
            data["documents"][ref] = {"text": text, "sha256": hashlib.sha256(raw).hexdigest(), "truncated": len(raw) > MAX_DOCUMENT_BYTES}
            return {"path": ref, "available": True}
        except (OSError, ValueError, UnicodeError):
            return {"path": ref, "available": False}

    project_map = {}
    def project(path):
        ref = relative(path)
        if ref not in project_map:
            readme = path / "README.md"
            title = path.name
            if readme.is_file() and readme.resolve().is_relative_to(root):
                title = next((line.lstrip("# ") for line in readme.read_text(encoding="utf-8-sig").splitlines() if line.startswith("# ")), title)
            project_map[ref] = {"id": ref, "title": title, "source": document(relative(readme)) if readme.is_file() else None}
        return ref

    projects_root = root / "projects"
    if projects_root.exists():
        for child in sorted(projects_root.iterdir()):
            if not child.is_dir() or child.is_symlink(): continue
            nested = [p for p in child.iterdir() if p.is_dir() and not p.is_symlink() and (p / "README.md").is_file() and p.name not in {"archive", "research", "reports", "hardware", "wikis"}]
            if nested:
                for p in sorted(nested): project(p)
            else: project(child)

        # Explicit new records: invalid/partial files are visible as warnings.
        for path in sorted(projects_root.glob("**/observability/iterations/*.json")):
            try:
                if not path.resolve().is_relative_to(root): raise ValueError("记录路径越出仓库")
                item = read_json(path); validate_record(item, "iteration", root, resolve_ref=resolve_ref)
                expected = path.parent.parent.parent
                if resolve_ref(item["project"]) != resolve_ref(relative(expected)): raise ValueError("project 与记录所在目录不一致")
                project(expected)
                item = dict(item, source=document(relative(path)), source_kind="record", source_status=item["status"])
                item["evidence_links"] = [document(ref) for ref in item.get("evidence", [])]
                data["iterations"].append(item)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                data["warnings"].append(f"{relative(path)}: {exc}")

        # Historical CSV adapter: retain source verdicts; do not invent run IDs,
        # timestamps, durations, missing latency, or comparable protocols.
        for path in sorted(projects_root.glob("**/data/optimization-iterations.csv")):
            try:
                if not path.resolve().is_relative_to(root): raise ValueError("CSV 路径越出仓库")
                owner = path
                while owner.parent != projects_root and owner != root and owner.name != "reports": owner = owner.parent
                if owner.name != "reports": continue
                pid = project(owner.parent)
                source = document(relative(path))
                manifest = path.with_name("evidence-manifest.json")
                links = [document(relative(manifest))] if manifest.is_file() else []
                with path.open(encoding="utf-8-sig", newline="") as stream:
                    for index, row in enumerate(csv.DictReader(stream), 2):
                        status_text = row.get("status", "未记录")
                        status = "baseline" if status_text == "正式基准" else "confirmed" if status_text == "已完整确认并发布" else "not_promoted" if "未晋级" in status_text or "未联合晋级" in status_text else "inconclusive" if "未确认" in status_text else "observed"
                        value = row.get("throughput_tok_s", "")
                        number = float(value) if value else None
                        if number is not None and (not math.isfinite(number) or number < 0): raise ValueError(f"第{index}行吞吐无效")
                        data["iterations"].append({"schema_version": 1, "id": f"legacy-{hashlib.sha256(relative(path).encode()).hexdigest()[:8]}-{index}", "project": pid,
                            "round": row.get("round", "未记录"), "title": row.get("change", "未记录"),
                            "summary": row.get("explanation", ""), "workload": row.get("workload", "未记录"),
                            "status": status, "source_status": status_text, "recorded_at": None,
                            "metrics": {"throughput_tok_s": number}, "source": source, "source_line": index,
                            "source_kind": "historical_csv", "comparison_key": None, "baseline_id": None,
                            "evidence_links": links, "stages": [], "knowledge_refs": [], "change_refs": [],
                            "limitations": "历史汇总观测；配置/并发可能变化。缺少结构化协议身份，不自动计算配对收益或推断轮次耗时。"})
            except (OSError, ValueError, csv.Error) as exc:
                data["warnings"].append(f"{relative(path)}: {exc}")

    # Project ownership uses the longest existing project path.
    def owner_for(path):
        ref = relative(path)
        return next((pid for pid in sorted(project_map, key=len, reverse=True) if ref.startswith(pid + "/")), None)

    knowledge_files = sorted((root / "knowledge").glob("**/*.md")) if (root / "knowledge").exists() else []
    research_files = sorted(projects_root.glob("**/research/*/REPORT.md")) if projects_root.exists() else []
    for path in knowledge_files + research_files:
        try:
            ref = relative(path)
            meta = document(ref)
            if not meta["available"]: continue
            text = data["documents"][ref]["text"]
            title = next((line.lstrip("# ") for line in text.splitlines() if line.startswith("# ")), path.stem)
            category = "research" if path in research_files else path.relative_to(root / "knowledge").parts[0]
            summary = next((line.strip() for line in text.splitlines() if line.strip() and not line.startswith(("#", "|", "```"))), "未记录摘要")
            data["knowledge"].append({"id": ref, "title": title, "category": category, "project": owner_for(path), "summary": summary, "source": meta})
        except (OSError, ValueError) as exc: data["warnings"].append(f"{relative(path)}: {exc}")

    for path in sorted((root / "core/evolution/changes").glob("*.json")):
        try:
            if not path.resolve().is_relative_to(root): raise ValueError("变更路径越出仓库")
            item = read_json(path); validate_record(item, "change", root, resolve_ref=resolve_ref)
            data["changes"].append(dict(item, source=document(relative(path)), evidence_links=[document(ref) for ref in item.get("evidence", [])], file_links=[document(ref) for ref in item.get("files", [])]))
        except (OSError, ValueError, KeyError, TypeError) as exc: data["warnings"].append(f"{relative(path)}: {exc}")

    associations = root / "dashboard/associations.json"
    if associations.is_file():
        try:
            index = read_json(associations)
            if not isinstance(index, dict) or index.get("schema_version") != 1 or not isinstance(index.get("historical"), list):
                raise ValueError("关联索引 schema_version/historical 无效")
            for link in index["historical"]:
                if not isinstance(link, dict) or not isinstance(link.get("workloads"), list): raise ValueError("关联项需要 workloads")
                for field in ("knowledge_refs", "change_refs"):
                    if not isinstance(link.get(field, []), list) or not all(isinstance(ref, str) for ref in link.get(field, [])):
                        raise ValueError(f"关联项 {field} 无效")
                matches = [row for row in data["iterations"] if row["source_kind"] == "historical_csv" and row["source"]["path"] == link.get("source") and row["round"] == link.get("round") and row["workload"] in link["workloads"]]
                if not matches: data["warnings"].append(f"历史关联没有匹配记录: {link.get('source')} / {link.get('round')}")
                for row in matches:
                    row["knowledge_refs"] = list(dict.fromkeys(row["knowledge_refs"] + link.get("knowledge_refs", [])))
                    row["change_refs"] = list(dict.fromkeys(row["change_refs"] + link.get("change_refs", [])))
                    row["association_note"] = link.get("note", "人工关联索引")
        except (OSError, ValueError, TypeError, KeyError) as exc: data["warnings"].append(f"dashboard/associations.json: {exc}")

    # Referential integrity is shown rather than silently inventing relations.
    known = {k["id"]: k for k in data["knowledge"]}
    usage_index = {ref: {} for ref in known}
    changes = {c["id"] for c in data["changes"]}
    seen = set()
    for row in data["iterations"]:
        key = (row["project"], row["id"])
        if key in seen: data["warnings"].append(f"重复轮次身份: {key}")
        seen.add(key)
        row["uid"] = "::".join(key)
        uses = row.get("knowledge_uses", [])
        if uses:
            row["knowledge_refs"] = list(dict.fromkeys(
                row.get("knowledge_refs", []) + [use["ref"] for use in uses]
            ))
            for use in uses:
                if use["ref"] in usage_index:
                    usage_index[use["ref"]].setdefault(row["uid"], {
                        "uid": row["uid"], "project": row["project"], "round": row["round"],
                        "title": row["title"], "workload": row["workload"],
                        "recorded_at": row["recorded_at"], "usage": use["usage"],
                    })
        for ref in row.get("knowledge_refs", []):
            if ref not in known: data["warnings"].append(f"{row['uid']}: 经验引用不存在: {ref}")
        for ref in row.get("change_refs", []):
            if ref not in changes: data["warnings"].append(f"{row['uid']}: 框架变更不存在: {ref}")
    for ref, card in known.items():
        records = list(usage_index[ref].values())
        records.sort(key=lambda use: datetime.fromisoformat(use["recorded_at"].replace("Z", "+00:00")), reverse=True)
        card["uses"] = records
        card["usage_count"] = len(records)
    iterations = {(row["project"], row["id"]): row for row in data["iterations"]}
    for pid, info in project_map.items():
        ref = f"{pid}/observability/trajectory.json"
        try:
            path = resolve_ref(ref)
            if not path.is_file():
                continue
            trajectory = read_json(path)
            if not all(
                isinstance(trajectory[field], str) and trajectory[field].strip()
                for field in ("description", "note")
            ):
                raise ValueError("主轨迹需要说明与口径备注")
            stages = trajectory["stages"]
            if not isinstance(stages, list) or not stages or not all(isinstance(label, str) and label.strip() for label in stages):
                raise ValueError("主轨迹需要有序的阶段标签")
            tracks = trajectory["tracks"]
            if not isinstance(tracks, list) or not tracks:
                raise ValueError("主轨迹需要至少一个指标序列")
            for track in tracks:
                metric = track["metric"]
                points = track["points"]
                comparison_key = track.get("comparison_key")
                if (metric not in METRICS or not isinstance(track["description"], str)
                        or not track["description"].strip() or not isinstance(points, list)
                        or len(points) != len(stages)):
                    raise ValueError("每个指标序列必须定义口径并与阶段对齐")
                sources = {}
                for stage, point in zip(stages, points):
                    if point is None:
                        continue
                    row_id = point["id"]
                    row = iterations.get((pid, row_id))
                    if (row is None or row["metrics"].get(metric) is None
                            or not isinstance(point["label"], str) or not point["label"].strip()):
                        raise ValueError(f"主轨迹点需引用本项目实测记录并填写标签: {row_id}")
                    if comparison_key is not None and row.get("comparison_key") != comparison_key:
                        raise ValueError(f"主轨迹点的对照口径与轨迹配置不一致: {row_id}")
                    if point.get("reuse_from") != sources.get(row_id):
                        raise ValueError(f"复用主轨迹实测记录时需通过 reuse_from 标明原始阶段: {row_id}")
                    sources.setdefault(row_id, stage)
                if not sources:
                    raise ValueError("每个指标序列至少需要一个实测点")
            info["trajectory"] = trajectory
        except (OSError, ValueError, KeyError, TypeError) as exc:
            data["warnings"].append(f"{ref}: {exc}")
    from .chart_groups import validate_groups
    for pid, info in project_map.items():
        ref = f"{pid}/observability/chart-groups.json"
        try:
            path = within(root, ref)
            if path.is_file():
                info["chart_groups"] = validate_groups(read_json(path), {row["id"] for row in data["iterations"] if row["project"] == pid})
                document(ref)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            data["warnings"].append(f"{ref}: {exc}")
    log = git(root, "log", "-12", "--format=%h%x1f%aI%x1f%s", "--", *FRAMEWORK_PATHS)
    for line in log.splitlines():
        parts = line.split("\x1f", 2)
        if len(parts) == 3: data["commits"].append(dict(zip(("commit", "recorded_at", "title"), parts)))
    # NUL output supports spaces/newlines in Git paths. No diff content is read.
    paths = git(root, "status", "--porcelain=v1", "-z", "--", *FRAMEWORK_PATHS).split("\0")
    index = 0
    while index < len(paths):
        entry = paths[index]; index += 1
        if not entry: continue
        data["working_tree"].append({"status": entry[:2], "path": entry[3:]})
        if "R" in entry[:2] or "C" in entry[:2]: index += 1
    from .hardware import collect
    data["hardware"], data["hardware_documents"] = collect(root, document, data["warnings"])
    data["benchmarks"] = {}
    registry_path = root / "benchmarks/profiles.json"
    if registry_path.is_file():
        try:
            registry = read_json(registry_path)
            profiles = registry.get("profiles") if isinstance(registry, dict) else None
            if (not isinstance(profiles, dict) or registry.get("schema_version") != 1
                    or any(not isinstance(profile, dict) for profile in profiles.values())):
                raise ValueError("schema_version 或 profiles 无效")
            data["benchmarks"] = profiles
            data["benchmark_guide"] = document("benchmarks/README.md")
        except (OSError, ValueError) as exc:
            data["warnings"].append(f"benchmarks/profiles.json: {exc}")
    data["projects"] = list(project_map.values())
    data["changes"].sort(key=lambda r: datetime.fromisoformat(r["recorded_at"].replace("Z", "+00:00")), reverse=True)
    # Stable version prevents live refresh from destroying selections every poll.
    data["version"] = hashlib.sha256(json.dumps(data, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    data["generated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return data


def record_file(root: Path, kind: str, source: Path):
    root = root.resolve()
    record = read_json(source)
    validate_record(record, kind, root)
    base = within(root, record["project"]) / "observability/iterations" if kind == "iteration" else root / "core/evolution/changes"
    if not base.resolve().is_relative_to(root): raise ValueError("记录目录越出仓库")
    base.mkdir(parents=True, exist_ok=True)
    target = base / (record["id"] + ".json")
    # Same-directory hard link atomically publishes a fully written file and
    # fails if this identity already exists (unlike replace()).
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=base, suffix=".tmp", delete=False) as stream:
            temp = Path(stream.name)
            stream.write(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
            stream.flush(); os.fsync(stream.fileno())
        os.link(temp, target)
    finally:
        if temp is not None: temp.unlink(missing_ok=True)
    return target
