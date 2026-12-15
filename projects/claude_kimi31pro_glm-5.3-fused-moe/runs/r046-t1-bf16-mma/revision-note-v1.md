# R046 预运行修正记录

两次问题均在任何数值case和timing之前发现，不存在从这些版本取得的GPU结论。

1. **fragment坐标草稿**：初稿把K-half放在lane/8，误把 `[half,n,p,inner]`
   当成lane内4个BF16。寄存器要求为p=lane%4决定K pair、n=lane/4决定N，
   同一lane `[half,inner]`连续，即 `[n,p,half,inner]`展平为 `[32,4]`。
   见 `fragment-coordinate-correction-v1.md` 和保存的prelaunch draft。
2. **expert局部tile地址**：修订草稿的base仍写成 `global_m/8`，其中global_m含route*4096。
   对第二及以上route应只使用 `local_m/8`，否则越过专家边界。Task bwezxc0k0被停止，
   unit-v1.log为0字节，只有1925B build.ninja和空lock。保存
   `t1_packed_mma_probe-tile-address-draft-v2.cu`，SHA256
   `a8c67bc458613d20e10211d6297fe1b3527ba3820ca74417e6af59d81128d0ee`；
   launcher的exit仍为null，不能后期伪写成正常退出。

新版偏置为 `local_m/8 * (K/16)*128 + lane*4`，warp在真实M方向前进64，每个K16 tile
前进128 BF16。W1/W2的expert stride仍然K*4096。blocks=(8+1)*4096/64=576，
HIDDEN%64==0保证block不跨route，每route覆盖512个N8 tiles，每lane四个原BF16权重值。
旧unit/driver保存于run目录，启用新build-unit-v2、unit-v2.log和extension v2。
此项是地址修复，不修改容差、route、top-k、输入或performance gate。
