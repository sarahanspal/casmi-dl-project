# ---- Guard: can the frozen DiffMS decoder rebuild molecules from the TRUE fingerprint? (~2 min) ----
# If not, something in the setup is broken and every number after this would be meaningless -> stop the job now.
check_base = GraphTransformer(
    n_layers=5, input_dims=DECODER_INPUT_DIMS, hidden_mlp_dims=DIFFMS_HIDDEN_MLP_DIMS,
    hidden_dims=DIFFMS_HIDDEN_DIMS, output_dims=DECODER_OUTPUT_DIMS, act_fn_in=nn.ReLU(), act_fn_out=nn.ReLU(),
)
check_base.load_state_dict(BASE_DECODER_STATE)
check_decoder = ConditionedDecoder(check_base, use_adapters=False).to(DEVICE).eval()

check_records = val_records[:10]
N = 8
n_valid = 0
n_hits = 0
start_time = time.time()
for record in check_records:
    atom_indices = atoms_from_formula(record["formula"])
    n = len(atom_indices)
    X = F.one_hot(torch.tensor(atom_indices, device=DEVICE), num_classes=len(DIFFMS_ATOM_DECODER)).float()
    X = X.unsqueeze(0).expand(N, -1, -1).contiguous()
    y = graph_of_key[record["inchikey14"]].fingerprint.to(DEVICE).expand(N, -1)
    node_mask = torch.ones(N, n, dtype=torch.bool, device=DEVICE)
    bonds = diffusion.sample(check_decoder, X, y, node_mask, None, None, CFG.SAMPLING_STEPS).cpu().numpy()
    true_key = metric_key(record["smiles"])
    found = False
    for i in range(N):
        smiles = graph_to_smiles(atom_indices, bonds[i], n)
        if smiles is not None and CalcMolFormula(Chem.MolFromSmiles(smiles)) == record["formula"]:
            n_valid += 1
            if metric_key(smiles) == true_key:
                found = True
    n_hits += int(found)
validity = n_valid / (N * len(check_records))
print(f"guard ({CFG.SAMPLING_STEPS} steps, true fingerprint): validity {validity:.3f} | "
      f"true molecule found for {n_hits}/{len(check_records)} | {time.time() - start_time:.0f}s")
# On Kaggle (same code, same checkpoint) this gave validity 0.56 and 11/20 found.
assert validity >= CFG.GUARD_MIN_VALIDITY and n_hits >= CFG.GUARD_MIN_HITS, \
    "STOP: the decoder cannot rebuild molecules even from the true fingerprint -> setup is broken. Paste this output."
del check_base, check_decoder
torch.cuda.empty_cache()
