C59: N-column splitting full-width outputs, screening only.
For each expert, preserve all true rows R and all K and BF16 data; unchanged T/N semantics:
B base plus column*K, C base plus column, C leading dimension = whole N.
No N/T swap or sparse skipping. At R512/4096/8192 all N modes 64/128/256 first and
repeated output were bitwise the same as parent C50. R8192 three-round N256
16.579073/16.608768/16.624767 ms vs parent 16.962976/17.040352/16.990849 ms.
R4096 N256 11.208224/11.213952/11.216640 vs parent 11.149120/11.150784/11.152768.
Not all shape improved. Formal proof not this file, C61 separately actual original gate.
