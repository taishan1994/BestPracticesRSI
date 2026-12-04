"""Hardware report contract. Evidence completeness is not hardware acceptance."""
import math
from urllib.parse import urlsplit


def number(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def analyze(report, root):
    from .model import within, timestamp
    if not isinstance(report, dict) or report.get('schema_version') != 1 or not report.get('title') or not report.get('node'):
        raise ValueError('硬件报告需要 schema_version=1、title、node')
    timestamp(report.get('recorded_at'))
    if not isinstance(report.get('specifications'), list) or not isinstance(report.get('measurements'), list):
        raise ValueError('需要 specifications 和 measurements 数组')
    def refs(values):
        return isinstance(values, list) and bool(values) and all(isinstance(v, str) and within(root, v).is_file() for v in values)
    for spec in report['specifications']:
        if not isinstance(spec, dict) or not spec.get('name'):
            raise ValueError('规格项需要 name')
    rows = []
    for row in report['measurements']:
        if not isinstance(row, dict) or not row.get('name') or not row.get('unit'):
            raise ValueError('测试项需要 name 和 unit')
        measured, official = row.get('measured'), row.get('official')
        for v in (measured, official):
            if v is not None and not number(v): raise ValueError('实测和官标必须为正有限数或 null')
        load = row.get('load', {})
        if not isinstance(load, dict): raise ValueError('load 必须为对象')
        gaps = []
        if measured is None: gaps.append('未测')
        if not row.get('command') or not row.get('tool_version'): gaps.append('缺命令或工具版本')
        if not refs(row.get('evidence')): gaps.append('缺原始结果')
        if not refs(load.get('telemetry')): gaps.append('缺功耗/时钟/利用率/错误遥测')
        if load.get('coverage') != 1: gaps.append('未覆盖全部目标设备/链路')
        if not number(load.get('warmup_seconds')) or not number(load.get('steady_seconds')): gaps.append('缺预热或稳态窗口')
        repeats = load.get('repeats')
        if type(repeats) is not int or repeats < 3: gaps.append('独立重复不足3轮')
        sweep = load.get('sweep', [])
        valid = isinstance(sweep, list) and len(sweep) >= 3 and all(isinstance(p, dict) and number(p.get('size')) and number(p.get('rate')) for p in sweep)
        if not valid or any(a['size'] >= b['size'] for a,b in zip(sweep,sweep[1:])):
            gaps.append('缺递增负载扫描（至少3档）')
        elif abs(sweep[-1]['rate'] / sweep[-2]['rate'] - 1) > .05:
            gaps.append('最大两档未形成5%以内的平台')
        if not load.get('limit_analysis'): gaps.append('缺资源上限与限速分析')
        matched = row.get('measured_basis') and row.get('measured_basis') == row.get('official_basis')
        source = row.get('official_source')
        source_ok = isinstance(source, str) and urlsplit(source).scheme in {'http', 'https'} and bool(urlsplit(source).netloc)
        comparable = bool(matched and source_ok and number(measured) and number(official))
        rows.append(dict(row, saturation_gaps=gaps, saturation_complete=not gaps,
                         attainment_pct=100*measured/official if comparable else None))
    return dict(report, measurements=rows)


def collect(root, document, warnings):
    from .model import read_json
    reports = []
    for path in sorted((root/'projects').glob('**/hardware/reports/*.json')):
        try:
            if not path.resolve().is_relative_to(root): raise ValueError('报告越出仓库')
            item = analyze(read_json(path), root)
            item['source'] = document(path.relative_to(root).as_posix())
            for row in item['measurements']:
                row['evidence_links'] = [document(r) for r in row.get('evidence', []) + row.get('load', {}).get('telemetry', [])]
            reports.append(item)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            warnings.append(f'{path.relative_to(root)}: {exc}')
    # Existing acceptance documents remain available without inventing metrics.
    legacy = []
    for path in sorted((root/'projects').glob('**/hardware/acceptance/**/report.md')):
        legacy.append(document(path.relative_to(root).as_posix()))
    return reports, legacy
