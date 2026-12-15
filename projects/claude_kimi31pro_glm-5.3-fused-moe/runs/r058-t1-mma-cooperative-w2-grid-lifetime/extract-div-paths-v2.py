"""Print the complete compiler divergence paths for a host-side semantic review."""
from pathlib import Path
import re


rows = [line.strip() for line in (Path(__file__).resolve().parent / 'sass-unit-v2.txt').read_text().splitlines()
        if re.match(r'\s*/\*[0-9a-f]+\*/', line)]
instructions = {int(re.match(r'/\*([0-9a-f]+)\*/', row).group(1), 16): row for row in rows}
addresses = sorted(instructions)
for row in rows:
    if 'BRA.DIV' not in row:
        continue
    source = int(re.match(r'/\*([0-9a-f]+)\*/', row).group(1), 16)
    target = int(re.search(r'0x([0-9a-f]+)\s*;', row).group(1), 16)
    print(f'\nDIV {hex(source)} -> {hex(target)}')
    for address in addresses:
        if address < target:
            continue
        instruction = instructions[address]
        print(instruction)
        if re.search(r'\sBRA\s', instruction):
            break
