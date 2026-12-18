# Direction B - classical vs quantum probability

## Order effects and QQ equality

| group           | pair                         |   n_responses |   n_participants |   order_a |   order_a_ci_low |   order_a_ci_high |   order_b |   order_b_ci_low |   order_b_ci_high |      qq |   qq_ci_low |   qq_ci_high |   order_a_z_p |
|:----------------|:-----------------------------|--------------:|-----------------:|----------:|-----------------:|------------------:|----------:|-----------------:|------------------:|--------:|------------:|-------------:|--------------:|
| llm_all         | availability|fault_tolerance |          2880 |               60 |   -0.0743 |          -0.1042 |           -0.0417 |    0.0403 |           0.0007 |            0.0812 |  0.016  |     -0.0111 |       0.0417 |        0      |
| llm_all         | operability|maintainability  |          2879 |               60 |   -0.2026 |          -0.2558 |           -0.1479 |   -0.1907 |          -0.2578 |           -0.124  |  0.0864 |      0.0294 |       0.1453 |        0      |
| llm_all         | performance|scalability      |          2877 |               60 |   -0.0363 |          -0.0614 |           -0.0081 |    0.1123 |           0.0822 |            0.1443 | -0.0357 |     -0.0643 |      -0.0052 |        0.0239 |
| llm_all         | security|usability           |          2861 |               60 |   -0.0998 |          -0.1233 |           -0.0776 |   -0.1676 |          -0.2142 |           -0.118  | -0.0355 |     -0.0718 |       0.0018 |        0      |
| llm_all         | usability|look_and_feel      |          2878 |               60 |   -0.16   |          -0.1997 |           -0.1222 |    0.0665 |           0.0353 |            0.1009 |  0.0284 |     -0.026  |       0.0799 |        0      |
| llm_all         | ALL                          |         14375 |               60 |   -0.1152 |          -0.1378 |           -0.0917 |   -0.0277 |          -0.0584 |            0.002  |  0.0117 |     -0.009  |       0.0323 |        0      |
| llm:gemma3:4b   | availability|fault_tolerance |           480 |               10 |    0.0417 |           0.0417 |            0.0417 |    0.0875 |           0.0667 |            0.1083 | -0.0125 |     -0.025  |       0      |        0.1959 |
| llm:gemma3:4b   | operability|maintainability  |           480 |               10 |    0.0417 |           0.0417 |            0.0417 |    0.375  |           0.375  |            0.375  | -0.3333 |     -0.3333 |      -0.3333 |        0.0014 |
| llm:gemma3:4b   | performance|scalability      |           480 |               10 |   -0.0708 |          -0.0792 |           -0.0583 |    0.3    |           0.2917 |            0.3125 | -0.2292 |     -0.2417 |      -0.2167 |        0.0036 |
| llm:gemma3:4b   | security|usability           |           480 |               10 |    0.05   |           0.0417 |            0.0625 |    0.125  |           0.125  |            0.125  | -0.075  |     -0.0833 |      -0.0625 |        0.27   |
| llm:gemma3:4b   | usability|look_and_feel      |           480 |               10 |   -0.0292 |          -0.0417 |           -0.0167 |    0.0417 |           0.0417 |            0.0417 | -0.0708 |     -0.0833 |      -0.0583 |        0.0077 |
| llm:gemma3:4b   | ALL                          |          2400 |               10 |    0.0067 |           0.0025 |            0.0108 |    0.1858 |           0.18   |            0.1917 | -0.1442 |     -0.1492 |      -0.1392 |        0.6587 |
| llm:llama3.2:3b | availability|fault_tolerance |           480 |               10 |   -0.2083 |          -0.2458 |           -0.1708 |   -0.1833 |          -0.3083 |           -0.0833 |  0.1333 |      0.0625 |       0.2042 |        0      |
| llm:llama3.2:3b | operability|maintainability  |           480 |               10 |   -0.4292 |          -0.5    |           -0.3583 |   -0.2792 |          -0.3375 |           -0.2332 |  0.1    |     -0.0001 |       0.1833 |        0      |
| llm:llama3.2:3b | performance|scalability      |           480 |               10 |   -0.0542 |          -0.1083 |            0      |    0.0125 |          -0.0333 |            0.0625 |  0.0167 |     -0.0833 |       0.1167 |        0.1619 |
| llm:llama3.2:3b | security|usability           |           480 |               10 |   -0.1667 |          -0.1917 |           -0.1332 |   -0.1292 |          -0.1625 |           -0.0917 | -0.0625 |     -0.1083 |      -0.0083 |        0.0002 |
| llm:llama3.2:3b | usability|look_and_feel      |           480 |               10 |   -0.2875 |          -0.3417 |           -0.2208 |    0      |          -0.0208 |            0.0208 |  0.0708 |      0.0083 |       0.1417 |        0      |
| llm:llama3.2:3b | ALL                          |          2400 |               10 |   -0.2292 |          -0.25   |           -0.2025 |   -0.1158 |          -0.1308 |           -0.1017 |  0.0517 |      0.0291 |       0.0733 |        0      |
| llm:mistral:7b  | availability|fault_tolerance |           480 |               10 |   -0.1458 |          -0.1583 |           -0.1333 |    0.275  |           0.2583 |            0.2917 | -0.1292 |     -0.1542 |      -0.1042 |        0      |
| llm:mistral:7b  | operability|maintainability  |           479 |               10 |    0.0377 |           0.0167 |            0.0592 |   -0.2218 |          -0.2375 |           -0.2059 |  0.2594 |      0.2458 |       0.2762 |        0.0111 |
| llm:mistral:7b  | performance|scalability      |           477 |               10 |   -0.1681 |          -0.1709 |           -0.1667 |    0.1567 |           0.1344 |            0.1726 | -0.0054 |     -0.0219 |       0.0095 |        0      |
| llm:mistral:7b  | security|usability           |           461 |               10 |   -0.134  |          -0.1625 |           -0.1112 |   -0.3581 |          -0.3873 |           -0.3317 |  0.1336 |      0.1075 |       0.1557 |        0.0005 |
| llm:mistral:7b  | usability|look_and_feel      |           478 |               10 |   -0.0153 |          -0.0313 |            0.0022 |    0.3473 |           0.325  |            0.3685 | -0.3236 |     -0.3494 |      -0.2951 |        0.661  |
| llm:mistral:7b  | ALL                          |          2375 |               10 |   -0.0864 |          -0.092  |           -0.0809 |    0.0419 |           0.0367 |            0.0464 | -0.0163 |     -0.027  |      -0.007  |        0      |
| llm:phi4-mini   | availability|fault_tolerance |           480 |               10 |   -0.2208 |          -0.2417 |           -0.2042 |   -0.0292 |          -0.0625 |           -0.0042 |  0.0833 |      0.0583 |       0.1083 |        0      |
| llm:phi4-mini   | operability|maintainability  |           480 |               10 |   -0.2625 |          -0.4375 |           -0.1208 |   -0.5708 |          -0.6375 |           -0.4917 |  0.3333 |      0.175  |       0.4667 |        0      |
| llm:phi4-mini   | performance|scalability      |           480 |               10 |   -0.025  |          -0.0417 |            0      |   -0.0792 |          -0.1125 |           -0.0458 |  0.0625 |      0.0458 |       0.0792 |        0.5199 |
| llm:phi4-mini   | security|usability           |           480 |               10 |   -0.1375 |          -0.1792 |           -0.0958 |   -0.4417 |          -0.4875 |           -0.3958 | -0.2625 |     -0.3126 |      -0.2083 |        0.0012 |
| llm:phi4-mini   | usability|look_and_feel      |           480 |               10 |   -0.4125 |          -0.4292 |           -0.3917 |    0.0375 |           0.0167 |            0.0583 |  0.3    |      0.2458 |       0.3458 |        0      |
| llm:phi4-mini   | ALL                          |          2400 |               10 |   -0.2117 |          -0.2392 |           -0.1858 |   -0.2167 |          -0.2358 |           -0.1992 |  0.1033 |      0.0767 |       0.1283 |        0      |
| llm:qwen2.5:3b  | availability|fault_tolerance |           480 |               10 |    0.0208 |           0.0042 |            0.0375 |    0.0583 |           0.0417 |            0.075  |  0.0125 |      0      |       0.0292 |        0.6477 |
| llm:qwen2.5:3b  | operability|maintainability  |           480 |               10 |   -0.3292 |          -0.3625 |           -0.2917 |   -0.25   |          -0.25   |           -0.25   |  0.0792 |      0.0417 |       0.1125 |        0      |
| llm:qwen2.5:3b  | performance|scalability      |           480 |               10 |   -0.0542 |          -0.0833 |           -0.0167 |    0.1375 |           0.1292 |            0.15   |  0.0333 |      0.0208 |       0.0417 |        0.2353 |
| llm:qwen2.5:3b  | security|usability           |           480 |               10 |   -0.2    |          -0.2167 |           -0.1833 |   -0.0833 |          -0.0833 |           -0.0833 |  0.1167 |      0.1    |       0.1333 |        0      |
| llm:qwen2.5:3b  | usability|look_and_feel      |           480 |               10 |   -0.1667 |          -0.1667 |           -0.1667 |   -0.0083 |          -0.0208 |            0      |  0.1417 |      0.1208 |       0.1625 |        0      |
| llm:qwen2.5:3b  | ALL                          |          2400 |               10 |   -0.1458 |          -0.1542 |           -0.1358 |   -0.0292 |          -0.0325 |           -0.0258 |  0.0767 |      0.0683 |       0.0842 |        0      |
| llm:qwen2.5:7b  | availability|fault_tolerance |           480 |               10 |    0.0667 |           0.0542 |            0.0792 |    0.0333 |           0.0083 |            0.0583 |  0.0083 |     -0.0083 |       0.0292 |        0.1424 |
| llm:qwen2.5:7b  | operability|maintainability  |           480 |               10 |   -0.275  |          -0.2958 |           -0.2542 |   -0.1958 |          -0.2167 |           -0.1792 |  0.0792 |      0.0542 |       0.1042 |        0      |
| llm:qwen2.5:7b  | performance|scalability      |           480 |               10 |    0.1542 |           0.1417 |            0.1667 |    0.1458 |           0.1208 |            0.1708 | -0.0917 |     -0.1208 |      -0.0625 |        0.0004 |
| llm:qwen2.5:7b  | security|usability           |           480 |               10 |   -0.0417 |          -0.0417 |           -0.0417 |   -0.1042 |          -0.1208 |           -0.0875 | -0.0625 |     -0.0792 |      -0.0458 |        0.3044 |
| llm:qwen2.5:7b  | usability|look_and_feel      |           480 |               10 |   -0.05   |          -0.0875 |           -0.0125 |   -0.0167 |          -0.0292 |           -0.0042 |  0.05   |      0.0125 |       0.0833 |        0.239  |
| llm:qwen2.5:7b  | ALL                          |          2400 |               10 |   -0.0292 |          -0.0408 |           -0.0175 |   -0.0275 |          -0.0367 |           -0.0192 | -0.0033 |     -0.015  |       0.0083 |        0.1387 |

## Model comparison (lower AIC/BIC is better)

| group           | pair                         | model                     |   params |    loglik |      aic |      bic |
|:----------------|:-----------------------------|:--------------------------|---------:|----------:|---------:|---------:|
| llm_all         | availability|fault_tolerance | classical                 |        3 | -3656.37  | 7318.75  | 7336.64  |
| llm_all         | availability|fault_tolerance | saturated_order_dependent |        6 | -3645.6   | 7303.2   | 7338.99  |
| llm_all         | availability|fault_tolerance | quantum_2d                |        3 | -4183.28  | 8372.56  | 8390.45  |
| llm_all         | operability|maintainability  | classical                 |        3 | -3786.96  | 7579.93  | 7597.82  |
| llm_all         | operability|maintainability  | saturated_order_dependent |        6 | -3610.91  | 7233.83  | 7269.62  |
| llm_all         | operability|maintainability  | quantum_2d                |        3 | -4146.17  | 8298.33  | 8316.23  |
| llm_all         | performance|scalability      | classical                 |        3 | -3510.79  | 7027.59  | 7045.48  |
| llm_all         | performance|scalability      | saturated_order_dependent |        6 | -3491.3   | 6994.59  | 7030.38  |
| llm_all         | performance|scalability      | quantum_2d                |        3 | -4062.98  | 8131.96  | 8149.85  |
| llm_all         | security|usability           | classical                 |        3 | -3878.39  | 7762.79  | 7780.66  |
| llm_all         | security|usability           | saturated_order_dependent |        6 | -3826.51  | 7665.03  | 7700.78  |
| llm_all         | security|usability           | quantum_2d                |        3 | -4081.97  | 8169.95  | 8187.82  |
| llm_all         | usability|look_and_feel      | classical                 |        3 | -3642.74  | 7291.49  | 7309.38  |
| llm_all         | usability|look_and_feel      | saturated_order_dependent |        6 | -3601.1   | 7214.2   | 7249.99  |
| llm_all         | usability|look_and_feel      | quantum_2d                |        3 | -4240.01  | 8486.01  | 8503.91  |
| llm:gemma3:4b   | availability|fault_tolerance | classical                 |        3 |  -432.466 |  870.933 |  883.454 |
| llm:gemma3:4b   | availability|fault_tolerance | saturated_order_dependent |        6 |  -420.654 |  853.307 |  878.35  |
| llm:gemma3:4b   | availability|fault_tolerance | quantum_2d                |        3 |  -472.695 |  951.39  |  963.912 |
| llm:gemma3:4b   | operability|maintainability  | classical                 |        3 |  -304.341 |  614.682 |  627.204 |
| llm:gemma3:4b   | operability|maintainability  | saturated_order_dependent |        6 |  -245.71  |  503.42  |  528.463 |
| llm:gemma3:4b   | operability|maintainability  | quantum_2d                |        3 |  -324.957 |  655.914 |  668.435 |
| llm:gemma3:4b   | performance|scalability      | classical                 |        3 |  -399.346 |  804.691 |  817.212 |
| llm:gemma3:4b   | performance|scalability      | saturated_order_dependent |        6 |  -374.995 |  761.99  |  787.033 |
| llm:gemma3:4b   | performance|scalability      | quantum_2d                |        3 |  -499.238 | 1004.48  | 1017     |
| llm:gemma3:4b   | security|usability           | classical                 |        3 |  -606.427 | 1218.85  | 1231.38  |
| llm:gemma3:4b   | security|usability           | saturated_order_dependent |        6 |  -598.295 | 1208.59  | 1233.63  |
| llm:gemma3:4b   | security|usability           | quantum_2d                |        3 |  -652.294 | 1310.59  | 1323.11  |
| llm:gemma3:4b   | usability|look_and_feel      | classical                 |        3 |  -332.019 |  670.038 |  682.559 |
| llm:gemma3:4b   | usability|look_and_feel      | saturated_order_dependent |        6 |  -326.386 |  664.772 |  689.814 |
| llm:gemma3:4b   | usability|look_and_feel      | quantum_2d                |        3 |  -483.505 |  973.01  |  985.531 |
| llm:llama3.2:3b | availability|fault_tolerance | classical                 |        3 |  -608.119 | 1222.24  | 1234.76  |
| llm:llama3.2:3b | availability|fault_tolerance | saturated_order_dependent |        6 |  -580.97  | 1173.94  | 1198.98  |
| llm:llama3.2:3b | availability|fault_tolerance | quantum_2d                |        3 |  -705.648 | 1417.3   | 1429.82  |
| llm:llama3.2:3b | operability|maintainability  | classical                 |        3 |  -612.289 | 1230.58  | 1243.1   |
| llm:llama3.2:3b | operability|maintainability  | saturated_order_dependent |        6 |  -557.795 | 1127.59  | 1152.63  |
| llm:llama3.2:3b | operability|maintainability  | quantum_2d                |        3 |  -571.13  | 1148.26  | 1160.78  |
| llm:llama3.2:3b | performance|scalability      | classical                 |        3 |  -583.368 | 1172.74  | 1185.26  |
| llm:llama3.2:3b | performance|scalability      | saturated_order_dependent |        6 |  -582.329 | 1176.66  | 1201.7   |
| llm:llama3.2:3b | performance|scalability      | quantum_2d                |        3 |  -670.68  | 1347.36  | 1359.88  |
| llm:llama3.2:3b | security|usability           | classical                 |        3 |  -596.823 | 1199.65  | 1212.17  |
| llm:llama3.2:3b | security|usability           | saturated_order_dependent |        6 |  -585.811 | 1183.62  | 1208.66  |
| llm:llama3.2:3b | security|usability           | quantum_2d                |        3 |  -612.212 | 1230.42  | 1242.95  |
| llm:llama3.2:3b | usability|look_and_feel      | classical                 |        3 |  -627.784 | 1261.57  | 1274.09  |
| llm:llama3.2:3b | usability|look_and_feel      | saturated_order_dependent |        6 |  -604.504 | 1221.01  | 1246.05  |
| llm:llama3.2:3b | usability|look_and_feel      | quantum_2d                |        3 |  -745.274 | 1496.55  | 1509.07  |
| llm:mistral:7b  | availability|fault_tolerance | classical                 |        3 |  -431.384 |  868.768 |  881.289 |
| llm:mistral:7b  | availability|fault_tolerance | saturated_order_dependent |        6 |  -399.189 |  810.378 |  835.42  |
| llm:mistral:7b  | availability|fault_tolerance | quantum_2d                |        3 |  -595.623 | 1197.25  | 1209.77  |
| llm:mistral:7b  | operability|maintainability  | classical                 |        3 |  -224.791 |  455.582 |  468.097 |
| llm:mistral:7b  | operability|maintainability  | saturated_order_dependent |        6 |  -179.802 |  371.603 |  396.633 |
| llm:mistral:7b  | operability|maintainability  | quantum_2d                |        3 |  -330.136 |  666.273 |  678.788 |
| llm:mistral:7b  | performance|scalability      | classical                 |        3 |  -415.53  |  837.059 |  849.562 |
| llm:mistral:7b  | performance|scalability      | saturated_order_dependent |        6 |  -385.144 |  782.289 |  807.294 |
| llm:mistral:7b  | performance|scalability      | quantum_2d                |        3 |  -572.541 | 1151.08  | 1163.58  |
| llm:mistral:7b  | security|usability           | classical                 |        3 |  -504.817 | 1015.63  | 1028.03  |
| llm:mistral:7b  | security|usability           | saturated_order_dependent |        6 |  -461.525 |  935.05  |  959.851 |
| llm:mistral:7b  | security|usability           | quantum_2d                |        3 |  -672.838 | 1351.68  | 1364.08  |
| llm:mistral:7b  | usability|look_and_feel      | classical                 |        3 |  -491.704 |  989.409 | 1001.92  |
| llm:mistral:7b  | usability|look_and_feel      | saturated_order_dependent |        6 |  -455.754 |  923.507 |  948.525 |
| llm:mistral:7b  | usability|look_and_feel      | quantum_2d                |        3 |  -605.741 | 1217.48  | 1229.99  |
| llm:phi4-mini   | availability|fault_tolerance | classical                 |        3 |  -571.672 | 1149.34  | 1161.87  |
| llm:phi4-mini   | availability|fault_tolerance | saturated_order_dependent |        6 |  -553.978 | 1119.95  | 1145     |
| llm:phi4-mini   | availability|fault_tolerance | quantum_2d                |        3 |  -694.952 | 1395.9   | 1408.43  |
| llm:phi4-mini   | operability|maintainability  | classical                 |        3 |  -507.178 | 1020.36  | 1032.88  |
| llm:phi4-mini   | operability|maintainability  | saturated_order_dependent |        6 |  -398.894 |  809.788 |  834.831 |
| llm:phi4-mini   | operability|maintainability  | quantum_2d                |        3 |  -670.754 | 1347.51  | 1360.03  |
| llm:phi4-mini   | performance|scalability      | classical                 |        3 |  -588.938 | 1183.88  | 1196.4   |
| llm:phi4-mini   | performance|scalability      | saturated_order_dependent |        6 |  -586.898 | 1185.8   | 1210.84  |
| llm:phi4-mini   | performance|scalability      | quantum_2d                |        3 |  -663.994 | 1333.99  | 1346.51  |
| llm:phi4-mini   | security|usability           | classical                 |        3 |  -587.392 | 1180.79  | 1193.31  |
| llm:phi4-mini   | security|usability           | saturated_order_dependent |        6 |  -534.582 | 1081.16  | 1106.21  |
| llm:phi4-mini   | security|usability           | quantum_2d                |        3 |  -572.761 | 1151.52  | 1164.04  |
| llm:phi4-mini   | usability|look_and_feel      | classical                 |        3 |  -525.459 | 1056.92  | 1069.44  |
| llm:phi4-mini   | usability|look_and_feel      | saturated_order_dependent |        6 |  -469.455 |  950.91  |  975.952 |
| llm:phi4-mini   | usability|look_and_feel      | quantum_2d                |        3 |  -630.335 | 1266.67  | 1279.19  |
| llm:qwen2.5:3b  | availability|fault_tolerance | classical                 |        3 |  -588.118 | 1182.24  | 1194.76  |
| llm:qwen2.5:3b  | availability|fault_tolerance | saturated_order_dependent |        6 |  -586.578 | 1185.15  | 1210.2   |
| llm:qwen2.5:3b  | availability|fault_tolerance | quantum_2d                |        3 |  -686.605 | 1379.21  | 1391.73  |
| llm:qwen2.5:3b  | operability|maintainability  | classical                 |        3 |  -397.767 |  801.534 |  814.055 |
| llm:qwen2.5:3b  | operability|maintainability  | saturated_order_dependent |        6 |  -313.195 |  638.39  |  663.433 |
| llm:qwen2.5:3b  | operability|maintainability  | quantum_2d                |        3 |  -347.426 |  700.853 |  713.374 |
| llm:qwen2.5:3b  | performance|scalability      | classical                 |        3 |  -588.872 | 1183.74  | 1196.27  |
| llm:qwen2.5:3b  | performance|scalability      | saturated_order_dependent |        6 |  -580.645 | 1173.29  | 1198.33  |
| llm:qwen2.5:3b  | performance|scalability      | quantum_2d                |        3 |  -690.93  | 1387.86  | 1400.38  |
| llm:qwen2.5:3b  | security|usability           | classical                 |        3 |  -435.695 |  877.391 |  889.912 |
| llm:qwen2.5:3b  | security|usability           | saturated_order_dependent |        6 |  -421.434 |  854.867 |  879.91  |
| llm:qwen2.5:3b  | security|usability           | quantum_2d                |        3 |  -493.448 |  992.896 | 1005.42  |
| llm:qwen2.5:3b  | usability|look_and_feel      | classical                 |        3 |  -397.123 |  800.245 |  812.767 |
| llm:qwen2.5:3b  | usability|look_and_feel      | saturated_order_dependent |        6 |  -387.281 |  786.561 |  811.604 |
| llm:qwen2.5:3b  | usability|look_and_feel      | quantum_2d                |        3 |  -475.074 |  956.148 |  968.669 |
| llm:qwen2.5:7b  | availability|fault_tolerance | classical                 |        3 |  -617.427 | 1240.85  | 1253.38  |
| llm:qwen2.5:7b  | availability|fault_tolerance | saturated_order_dependent |        6 |  -615.78  | 1243.56  | 1268.6   |
| llm:qwen2.5:7b  | availability|fault_tolerance | quantum_2d                |        3 |  -709.973 | 1425.95  | 1438.47  |
| llm:qwen2.5:7b  | operability|maintainability  | classical                 |        3 |  -367.907 |  741.815 |  754.336 |
| llm:qwen2.5:7b  | operability|maintainability  | saturated_order_dependent |        6 |  -307.39  |  626.78  |  651.822 |
| llm:qwen2.5:7b  | operability|maintainability  | quantum_2d                |        3 |  -333.393 |  672.786 |  685.308 |
| llm:qwen2.5:7b  | performance|scalability      | classical                 |        3 |  -518.14  | 1042.28  | 1054.8   |
| llm:qwen2.5:7b  | performance|scalability      | saturated_order_dependent |        6 |  -495.075 | 1002.15  | 1027.19  |
| llm:qwen2.5:7b  | performance|scalability      | quantum_2d                |        3 |  -619.075 | 1244.15  | 1256.67  |
| llm:qwen2.5:7b  | security|usability           | classical                 |        3 |  -467.277 |  940.555 |  953.076 |
| llm:qwen2.5:7b  | security|usability           | saturated_order_dependent |        6 |  -462.452 |  936.905 |  961.948 |
| llm:qwen2.5:7b  | security|usability           | quantum_2d                |        3 |  -552.229 | 1110.46  | 1122.98  |
| llm:qwen2.5:7b  | usability|look_and_feel      | classical                 |        3 |  -495.002 |  996.004 | 1008.52  |
| llm:qwen2.5:7b  | usability|look_and_feel      | saturated_order_dependent |        6 |  -493.767 |  999.535 | 1024.58  |
| llm:qwen2.5:7b  | usability|look_and_feel      | quantum_2d                |        3 |  -587.497 | 1180.99  | 1193.52  |

## Conjunction judgments

| group           | pair                         |    n |   fallacy_rate |   mean_excess |   wilcoxon_p_greater |
|:----------------|:-----------------------------|-----:|---------------:|--------------:|---------------------:|
| llm_all         | availability|fault_tolerance | 1391 |         0.7024 |       26.9504 |                    0 |
| llm_all         | operability|maintainability  | 1368 |         0.7727 |       23.1586 |                    0 |
| llm_all         | performance|scalability      | 1378 |         0.7061 |       24.1401 |                    0 |
| llm_all         | security|usability           | 1360 |         0.7169 |       32.1022 |                    0 |
| llm_all         | usability|look_and_feel      | 1371 |         0.7119 |       27.0635 |                    0 |
| llm_all         | ALL                          | 6868 |         0.7219 |       26.674  |                    0 |
| llm:gemma3:4b   | availability|fault_tolerance |  240 |         0.9208 |       18.9333 |                    0 |
| llm:gemma3:4b   | operability|maintainability  |  240 |         0.9625 |       18.3667 |                    0 |
| llm:gemma3:4b   | performance|scalability      |  240 |         0.9458 |       26      |                    0 |
| llm:gemma3:4b   | security|usability           |  240 |         1      |       43.6292 |                    0 |
| llm:gemma3:4b   | usability|look_and_feel      |  240 |         0.9833 |       31.4417 |                    0 |
| llm:gemma3:4b   | ALL                          | 1200 |         0.9625 |       27.6742 |                    0 |
| llm:llama3.2:3b | availability|fault_tolerance |  240 |         0.8292 |       21.2375 |                    0 |
| llm:llama3.2:3b | operability|maintainability  |  240 |         0.8792 |       26.5833 |                    0 |
| llm:llama3.2:3b | performance|scalability      |  240 |         0.8667 |       21.8375 |                    0 |
| llm:llama3.2:3b | security|usability           |  240 |         0.8125 |       29.9292 |                    0 |
| llm:llama3.2:3b | usability|look_and_feel      |  240 |         0.9208 |       37.3125 |                    0 |
| llm:llama3.2:3b | ALL                          | 1200 |         0.8617 |       27.38   |                    0 |
| llm:mistral:7b  | availability|fault_tolerance |  219 |         0.7397 |       45.8858 |                    0 |
| llm:mistral:7b  | operability|maintainability  |  178 |         0.8596 |       41.9382 |                    0 |
| llm:mistral:7b  | performance|scalability      |  200 |         0.825  |       44.12   |                    0 |
| llm:mistral:7b  | security|usability           |  192 |         0.776  |       44.2708 |                    0 |
| llm:mistral:7b  | usability|look_and_feel      |  204 |         0.7108 |       34.8039 |                    0 |
| llm:mistral:7b  | ALL                          |  993 |         0.7795 |       42.2336 |                    0 |
| llm:phi4-mini   | availability|fault_tolerance |  212 |         0.7642 |       19.7642 |                    0 |
| llm:phi4-mini   | operability|maintainability  |  230 |         0.6739 |        5.2522 |                    0 |
| llm:phi4-mini   | performance|scalability      |  218 |         0.6193 |       10.7798 |                    0 |
| llm:phi4-mini   | security|usability           |  208 |         0.7885 |       20.6731 |                    0 |
| llm:phi4-mini   | usability|look_and_feel      |  207 |         0.8937 |       22.9372 |                    0 |
| llm:phi4-mini   | ALL                          | 1075 |         0.7451 |       15.6242 |                    0 |
| llm:qwen2.5:3b  | availability|fault_tolerance |  240 |         0.375  |       32.2917 |                    0 |
| llm:qwen2.5:3b  | operability|maintainability  |  240 |         0.4167 |       23.1458 |                    0 |
| llm:qwen2.5:3b  | performance|scalability      |  240 |         0.2333 |       14.5417 |                    0 |
| llm:qwen2.5:3b  | security|usability           |  240 |         0.4542 |       32.6875 |                    0 |
| llm:qwen2.5:3b  | usability|look_and_feel      |  240 |         0.2667 |       17.5625 |                    0 |
| llm:qwen2.5:3b  | ALL                          | 1200 |         0.3492 |       24.0458 |                    0 |
| llm:qwen2.5:7b  | availability|fault_tolerance |  240 |         0.5958 |       24.4083 |                    0 |
| llm:qwen2.5:7b  | operability|maintainability  |  240 |         0.8625 |       27.7708 |                    0 |
| llm:qwen2.5:7b  | performance|scalability      |  240 |         0.7583 |       29.6667 |                    0 |
| llm:qwen2.5:7b  | security|usability           |  240 |         0.4917 |       22.3333 |                    0 |
| llm:qwen2.5:7b  | usability|look_and_feel      |  240 |         0.5208 |       18.9167 |                    0 |
| llm:qwen2.5:7b  | ALL                          | 1200 |         0.6458 |       24.6192 |                    0 |
