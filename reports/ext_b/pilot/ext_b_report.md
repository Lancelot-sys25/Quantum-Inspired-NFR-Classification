# Direction B - classical vs quantum probability

## Order effects and QQ equality

| group           | pair                         |   n_responses |   n_participants |   order_a |   order_a_ci_low |   order_a_ci_high |   order_b |   order_b_ci_low |   order_b_ci_high |      qq |   qq_ci_low |   qq_ci_high |   order_a_z_p |
|:----------------|:-----------------------------|--------------:|-----------------:|----------:|-----------------:|------------------:|----------:|-----------------:|------------------:|--------:|------------:|-------------:|--------------:|
| llm_all         | availability|fault_tolerance |            84 |                6 |   -0.1905 |          -0.381  |           -0.0476 |   -0.0476 |          -0.2381 |            0.0952 |  0      |     -0.0952 |       0.0952 |        0.0685 |
| llm_all         | operability|maintainability  |            96 |                6 |   -0.3333 |          -0.4792 |           -0.2083 |   -0.1667 |          -0.25   |           -0.125  |  0.1667 |      0      |       0.3443 |        0.0004 |
| llm_all         | performance|scalability      |            72 |                6 |   -0.1667 |          -0.3333 |           -0.0278 |    0      |          -0.1667 |            0.1389 | -0.0556 |     -0.1389 |       0.0278 |        0.1573 |
| llm_all         | security|usability           |            60 |                6 |   -0.4333 |          -0.5333 |           -0.3333 |   -0.2667 |          -0.4333 |           -0.1333 |  0.1667 |      0      |       0.3    |        0.0006 |
| llm_all         | usability|look_and_feel      |            48 |                6 |   -0.25   |          -0.4167 |           -0.0833 |   -0.0417 |          -0.1667 |            0.125  |  0.125  |     -0.0833 |       0.2917 |        0.0736 |
| llm_all         | ALL                          |           360 |                6 |   -0.2722 |          -0.3556 |           -0.2056 |   -0.1056 |          -0.2111 |           -0.0278 |  0.0778 |      0.0333 |       0.1278 |        0      |
| llm:llama3.2:3b | availability|fault_tolerance |            42 |                3 |   -0.381  |          -0.5714 |           -0.2857 |   -0.2381 |          -0.4286 |           -0.1429 |  0.1429 |      0.1429 |       0.1429 |        0.0063 |
| llm:llama3.2:3b | operability|maintainability  |            48 |                3 |   -0.4583 |          -0.625  |           -0.25   |   -0.2083 |          -0.375  |           -0.125  |  0.25   |     -0.125  |       0.5    |        0.0015 |
| llm:llama3.2:3b | performance|scalability      |            36 |                3 |   -0.3333 |          -0.5    |           -0.1667 |   -0.1667 |          -0.3333 |            0      |  0.0556 |      0      |       0.1667 |        0.0339 |
| llm:llama3.2:3b | security|usability           |            30 |                3 |   -0.4667 |          -0.6    |           -0.2    |   -0.3333 |          -0.6    |            0      |  0.1333 |     -0.2    |       0.4    |        0.0099 |
| llm:llama3.2:3b | usability|look_and_feel      |            24 |                3 |    0      |           0      |            0      |    0.0833 |           0      |            0.25   | -0.0833 |     -0.25   |       0      |        1      |
| llm:llama3.2:3b | ALL                          |           180 |                3 |   -0.3556 |          -0.4333 |           -0.3    |   -0.1889 |          -0.3667 |           -0.0667 |  0.1222 |      0.0667 |       0.1667 |        0      |
| llm:qwen2.5:3b  | availability|fault_tolerance |            42 |                3 |    0      |           0      |            0      |    0.1429 |           0.1429 |            0.1429 | -0.1429 |     -0.1429 |      -0.1429 |        1      |
| llm:qwen2.5:3b  | operability|maintainability  |            48 |                3 |   -0.2083 |          -0.25   |           -0.125  |   -0.125  |          -0.125  |           -0.125  |  0.0833 |      0      |       0.125  |        0.0409 |
| llm:qwen2.5:3b  | performance|scalability      |            36 |                3 |    0      |           0      |            0      |    0.1667 |           0.1667 |            0.1667 | -0.1667 |     -0.1667 |      -0.1667 |        1      |
| llm:qwen2.5:3b  | security|usability           |            30 |                3 |   -0.4    |          -0.4    |           -0.4    |   -0.2    |          -0.2    |           -0.2    |  0.2    |      0.2    |       0.2    |        0.0062 |
| llm:qwen2.5:3b  | usability|look_and_feel      |            24 |                3 |   -0.5    |          -0.5    |           -0.5    |   -0.1667 |          -0.25   |            0      |  0.3333 |      0.25   |       0.5    |        0.0143 |
| llm:qwen2.5:3b  | ALL                          |           180 |                3 |   -0.1889 |          -0.2    |           -0.1667 |   -0.0222 |          -0.0333 |            0      |  0.0333 |      0      |       0.0667 |        0.0074 |

## Model comparison (lower AIC/BIC is better)

| group           | pair                         | model                     |   params |   loglik |     aic |     bic |
|:----------------|:-----------------------------|:--------------------------|---------:|---------:|--------:|--------:|
| llm_all         | availability|fault_tolerance | classical                 |        3 | -109.179 | 224.357 | 231.649 |
| llm_all         | availability|fault_tolerance | saturated_order_dependent |        6 | -107.159 | 226.318 | 240.903 |
| llm_all         | availability|fault_tolerance | quantum_2d                |        3 | -126.501 | 259.002 | 266.294 |
| llm_all         | operability|maintainability  | classical                 |        3 |  -95.781 | 197.561 | 205.254 |
| llm_all         | operability|maintainability  | saturated_order_dependent |        6 |  -84.388 | 180.777 | 196.163 |
| llm_all         | operability|maintainability  | quantum_2d                |        3 |  -90.713 | 187.426 | 195.119 |
| llm_all         | performance|scalability      | classical                 |        3 |  -86.521 | 179.043 | 185.873 |
| llm_all         | performance|scalability      | saturated_order_dependent |        6 |  -83.016 | 178.032 | 191.692 |
| llm_all         | performance|scalability      | quantum_2d                |        3 |  -98.352 | 202.703 | 209.533 |
| llm_all         | security|usability           | classical                 |        3 |  -74.732 | 155.464 | 161.747 |
| llm_all         | security|usability           | saturated_order_dependent |        6 |  -64.96  | 141.92  | 154.486 |
| llm_all         | security|usability           | quantum_2d                |        3 |  -66.67  | 139.34  | 145.623 |
| llm_all         | usability|look_and_feel      | classical                 |        3 |  -60.419 | 126.837 | 132.451 |
| llm_all         | usability|look_and_feel      | saturated_order_dependent |        6 |  -58.551 | 129.102 | 140.33  |
| llm_all         | usability|look_and_feel      | quantum_2d                |        3 |  -65.299 | 136.599 | 142.212 |
| llm:llama3.2:3b | availability|fault_tolerance | classical                 |        3 |  -49.273 | 104.546 | 109.759 |
| llm:llama3.2:3b | availability|fault_tolerance | saturated_order_dependent |        6 |  -40.177 |  92.354 | 102.78  |
| llm:llama3.2:3b | availability|fault_tolerance | quantum_2d                |        3 |  -63.047 | 132.095 | 137.308 |
| llm:llama3.2:3b | operability|maintainability  | classical                 |        3 |  -56.366 | 118.733 | 124.346 |
| llm:llama3.2:3b | operability|maintainability  | saturated_order_dependent |        6 |  -48.595 | 109.19  | 120.418 |
| llm:llama3.2:3b | operability|maintainability  | quantum_2d                |        3 |  -53.67  | 113.34  | 118.953 |
| llm:llama3.2:3b | performance|scalability      | classical                 |        3 |  -47.105 | 100.21  | 104.96  |
| llm:llama3.2:3b | performance|scalability      | saturated_order_dependent |        6 |  -43.047 |  98.094 | 107.596 |
| llm:llama3.2:3b | performance|scalability      | quantum_2d                |        3 |  -54.1   | 114.199 | 118.95  |
| llm:llama3.2:3b | security|usability           | classical                 |        3 |  -40.537 |  87.073 |  91.277 |
| llm:llama3.2:3b | security|usability           | saturated_order_dependent |        6 |  -35.806 |  83.613 |  92.02  |
| llm:llama3.2:3b | security|usability           | quantum_2d                |        3 |  -39.357 |  84.714 |  88.918 |
| llm:llama3.2:3b | usability|look_and_feel      | classical                 |        3 |  -25.525 |  57.049 |  60.583 |
| llm:llama3.2:3b | usability|look_and_feel      | saturated_order_dependent |        6 |  -25.407 |  62.815 |  69.883 |
| llm:llama3.2:3b | usability|look_and_feel      | quantum_2d                |        3 |  -29.885 |  65.769 |  69.303 |
| llm:qwen2.5:3b  | availability|fault_tolerance | classical                 |        3 |  -56.017 | 118.034 | 123.247 |
| llm:qwen2.5:3b  | availability|fault_tolerance | saturated_order_dependent |        6 |  -55.205 | 122.41  | 132.836 |
| llm:qwen2.5:3b  | availability|fault_tolerance | quantum_2d                |        3 |  -63.261 | 132.522 | 137.735 |
| llm:qwen2.5:3b  | operability|maintainability  | classical                 |        3 |  -30.672 |  67.344 |  72.958 |
| llm:qwen2.5:3b  | operability|maintainability  | saturated_order_dependent |        6 |  -26.559 |  65.118 |  76.345 |
| llm:qwen2.5:3b  | operability|maintainability  | quantum_2d                |        3 |  -29.684 |  65.367 |  70.981 |
| llm:qwen2.5:3b  | performance|scalability      | classical                 |        3 |  -29.663 |  65.325 |  70.076 |
| llm:qwen2.5:3b  | performance|scalability      | saturated_order_dependent |        6 |  -27.073 |  66.147 |  75.648 |
| llm:qwen2.5:3b  | performance|scalability      | quantum_2d                |        3 |  -41.423 |  88.845 |  93.596 |
| llm:qwen2.5:3b  | security|usability           | classical                 |        3 |  -24.055 |  54.109 |  58.313 |
| llm:qwen2.5:3b  | security|usability           | saturated_order_dependent |        6 |  -17.601 |  47.202 |  55.61  |
| llm:qwen2.5:3b  | security|usability           | quantum_2d                |        3 |  -20.594 |  47.188 |  51.391 |
| llm:qwen2.5:3b  | usability|look_and_feel      | classical                 |        3 |  -24.274 |  54.547 |  58.082 |
| llm:qwen2.5:3b  | usability|look_and_feel      | saturated_order_dependent |        6 |  -21.134 |  54.268 |  61.337 |
| llm:qwen2.5:3b  | usability|look_and_feel      | quantum_2d                |        3 |  -25.646 |  57.293 |  60.827 |

## Conjunction judgments

| group           | pair                         |   n |   fallacy_rate |   mean_excess |   wilcoxon_p_greater |
|:----------------|:-----------------------------|----:|---------------:|--------------:|---------------------:|
| llm_all         | availability|fault_tolerance |  42 |         0.5714 |       27.1429 |               0      |
| llm_all         | operability|maintainability  |  48 |         0.6875 |       21.6875 |               0      |
| llm_all         | performance|scalability      |  36 |         0.5278 |       23.4722 |               0.0001 |
| llm_all         | security|usability           |  30 |         0.5333 |       16.9667 |               0.0002 |
| llm_all         | usability|look_and_feel      |  24 |         0.6667 |       35.8333 |               0.0006 |
| llm_all         | ALL                          | 180 |         0.6    |       24.4167 |               0      |
| llm:llama3.2:3b | availability|fault_tolerance |  21 |         0.7143 |       17.381  |               0.0003 |
| llm:llama3.2:3b | operability|maintainability  |  24 |         0.9583 |       27.75   |               0      |
| llm:llama3.2:3b | performance|scalability      |  18 |         0.8333 |       26.1111 |               0.0004 |
| llm:llama3.2:3b | security|usability           |  15 |         0.8667 |       22.6    |               0.0008 |
| llm:llama3.2:3b | usability|look_and_feel      |  12 |         1      |       50.4167 |               0.0002 |
| llm:llama3.2:3b | ALL                          |  90 |         0.8667 |       27.1667 |               0      |
| llm:qwen2.5:3b  | availability|fault_tolerance |  21 |         0.4286 |       36.9048 |               0.0029 |
| llm:qwen2.5:3b  | operability|maintainability  |  24 |         0.4167 |       15.625  |               0.0042 |
| llm:qwen2.5:3b  | performance|scalability      |  18 |         0.2222 |       20.8333 |               0.0294 |
| llm:qwen2.5:3b  | security|usability           |  15 |         0.2    |       11.3333 |               0.0544 |
| llm:qwen2.5:3b  | usability|look_and_feel      |  12 |         0.3333 |       21.25   |               0.0938 |
| llm:qwen2.5:3b  | ALL                          |  90 |         0.3333 |       21.6667 |               0      |
