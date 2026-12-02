# ---- ORACLE: frozen DiffMS decoder + TRUE fingerprint (no training needed; resumable). Runs only in the oracle job. ----
if getattr(CFG, "RUN_ORACLE", False):
    oracle_file = os.path.join(CFG.OUTPUT_DIR, "metrics_oracle.json")
    if os.path.exists(oracle_file):
        with open(oracle_file) as f:
            oracle_metrics = json.load(f)
        print("oracle already finished in an earlier run -> loaded from disk")
    else:
        oracle_base = GraphTransformer(
            n_layers=5, input_dims=DECODER_INPUT_DIMS, hidden_mlp_dims=DIFFMS_HIDDEN_MLP_DIMS,
            hidden_dims=DIFFMS_HIDDEN_DIMS, output_dims=DECODER_OUTPUT_DIMS, act_fn_in=nn.ReLU(), act_fn_out=nn.ReLU(),
        )
        oracle_base.load_state_dict(BASE_DECODER_STATE)
        oracle_decoder = ConditionedDecoder(oracle_base, use_adapters=False).to(DEVICE).eval()
        # the encoder only builds the batch; its fingerprint is replaced by the true one, so it needs no training
        set_seed(CFG.SEED)
        dummy_encoder = SpectrumSetEncoder(use_set_encoder=True).to(DEVICE).eval()

        def true_fingerprint(record):
            return graph_of_key[record["inchikey14"]].fingerprint

        oracle_metrics, oracle_rows = evaluate_model(dummy_encoder, oracle_decoder, test_records,
                                                     fingerprint_override_fn=true_fingerprint, label="oracle",
                                                     progress_path=os.path.join(CHECKPOINT_DIR, "eval_progress_oracle.csv"))
        oracle_rows.to_csv(os.path.join(CFG.OUTPUT_DIR, "per_molecule_oracle.csv"), index=False)
        with open(oracle_file, "w") as f:
            json.dump({k: float(v) for k, v in oracle_metrics.items()}, f, indent=2)
        del oracle_base, oracle_decoder
        torch.cuda.empty_cache()
    print("ORACLE (true fingerprint):", {k: round(v, 4) for k, v in oracle_metrics.items()})
else:
    print("oracle: not part of this job")
