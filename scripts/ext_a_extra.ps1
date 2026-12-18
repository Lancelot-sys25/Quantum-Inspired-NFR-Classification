# Extra Direction A runs for the journal draft (data-only projector; missing table cells).
# Results go to reports/ext_a/extra; dm_k3_iso is re-run in each job as a check that the splits match the main runs.
$env:HF_HOME="D:\nckh\.cache\hf"; $env:TEMP="D:\nckh\.cache\tmp"; $env:PYTHONPATH="scripts"
$py = ".\.venv\Scripts\python.exe"
$out = "reports\ext_a\extra"
$mp = "st:sentence-transformers/all-mpnet-base-v2"; $qm = "mean:Qwen/Qwen3-Embedding-0.6B"; $qs = "st:Qwen/Qwen3-Embedding-0.6B"
foreach ($enc in @($mp, $qm, $qs)) {
  & $py -u scripts\ext_a_run.py --dataset nice --protocol fewshot --repeats 10 --encoder $enc --models dm_k3_iso dm_k3_data_projector --out $out
}
& $py -u scripts\ext_a_run.py --dataset iso25010_sub --protocol fewshot --repeats 10 --encoder $mp --models dm_k3_iso dm_k3_data_projector --out $out
& $py -u scripts\ext_a_run.py --dataset nice --protocol full --encoder $mp --models dm_k3_iso dm_k3_data_projector --out $out
& $py -u scripts\ext_a_run.py --dataset nice --protocol full --encoder $qm --models dm_k3_iso dm_k3_data_projector dm_k5_iso dm_k3_iso_closedform --out $out
& $py -u scripts\ext_a_run.py --dataset nice --protocol full --encoder $qs --models dm_k3_iso dm_k3_data dm_k3_data_projector dm_k5_iso dm_k3_iso_closedform --out $out
& $py -u scripts\ext_a_run.py --dataset promise_exp --protocol full --encoder $qm --models dm_k3_iso dm_k3_data_projector dm_k5_iso dm_k3_iso_closedform --out $out
foreach ($ds in @("iso25010_sub", "iso25010_char")) {
  & $py -u scripts\ext_a_run.py --dataset $ds --protocol full --repeats 3 --encoder $mp --models dm_k3_iso dm_k3_data_projector dm_k5_iso dm_k3_iso_closedform --out $out
}
"ALL DONE"
