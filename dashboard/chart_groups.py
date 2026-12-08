"""Explicit plotting groups, independent of strict comparison identities."""
def validate_groups(config, records):
    if not isinstance(config, dict) or config.get('schema_version') != 1:
        raise ValueError('chart-groups schema_version 必须为1')
    groups = config.get('groups')
    if not isinstance(groups, list) or not groups:
        raise ValueError('chart-groups 需要非空groups')
    names, used = set(), set()
    for group in groups:
        if not isinstance(group, dict) or not isinstance(group.get('id'), str) or not group['id'] or group['id'] in names:
            raise ValueError('绘图分组id为空或重复')
        names.add(group['id'])
        if not all(isinstance(group.get(k), str) and group[k].strip() for k in ('title', 'note')):
            raise ValueError('绘图分组需要title和note')
        if not isinstance(group.get('points'), list) or not group['points']:
            raise ValueError('绘图分组需要points')
        for point in group['points']:
            if not isinstance(point, dict) or not isinstance(point.get('label'), str) or not point['label'].strip():
                raise ValueError('绘图点需要label')
            identity = point.get('id')
            if not isinstance(identity, str) or identity not in records or identity in used:
                raise ValueError('绘图点必须引用本项目唯一记录: '+str(identity))
            used.add(identity)
    if config.get('default_group') not in names:
        raise ValueError('默认绘图分组不存在')
    return config
