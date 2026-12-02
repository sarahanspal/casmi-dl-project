# ---- MIST: pretrained fingerprint predictor (replaces OUR fingerprint at test time; option A, no retraining) ----
# MIST (Goldman et al. 2023), checkpoints released with DiffMS (Zenodo 23303289, MIT licence).
# Steps for every val/test molecule:
#   1. give each peak a sub-formula of the (true) molecular formula, matched by mass   (MIST's input format)
#   2. run MIST on every spectrum of the molecule -> 4096 bit probabilities; average over the spectra
#   3. fold 4096 -> 2048 bits: bit i of the 2048-bit Morgan fingerprint = bit i OR bit i+2048 of the 4096-bit one
#      (exact for RDKit Morgan fingerprints; we checked it on real molecules)
# Both checkpoints (aug / noaug) are tried; the one with the higher fingerprint Tanimoto on the VAL set is used.
MIST_OVERRIDE = None
if getattr(CFG, "USE_MIST", False):
    from src.mist.models.checkpoint import load_mist_checkpoint
    from src.mist.utils.chem_utils import get_all_subsets, formula_to_dense
    from src.mist.models.scaled.chemistry import ION_LST as MIST_ION_LST

    # neutral mass change of each MIST adduct (ion m/z = fragment mass + shift)
    MIST_ADDUCT_SHIFT = {
        "[M+H]+": ELEMENT_MASS["H"] - ELECTRON_MASS,
        "[M+Na]+": ELEMENT_MASS["Na"] - ELECTRON_MASS,
        "[M+K]+": ELEMENT_MASS["K"] - ELECTRON_MASS,
        "[M-H2O+H]+": ELEMENT_MASS["H"] - ELECTRON_MASS - (2 * ELEMENT_MASS["H"] + ELEMENT_MASS["O"]),
        "[M+H3N+H]+": ELEMENT_MASS["H"] - ELECTRON_MASS + (ELEMENT_MASS["N"] + 3 * ELEMENT_MASS["H"]),
        "[M]+": -ELECTRON_MASS,
        "[M-H4O2+H]+": ELEMENT_MASS["H"] - ELECTRON_MASS - 2 * (2 * ELEMENT_MASS["H"] + ELEMENT_MASS["O"]),
    }
    # other spellings of the same adducts
    MIST_ADDUCT_ALIAS = {"[M+NH4]+": "[M+H3N+H]+", "[M+H-H2O]+": "[M-H2O+H]+", "[M-H2O+H]+": "[M-H2O+H]+",
                         "[M+H-2H2O]+": "[M-H4O2+H]+", "[M-2H2O+H]+": "[M-H4O2+H]+"}
    MIST_MAX_PEAKS = 60
    subset_cache = {}

    def mist_peak_list(spectrum, formula_string):
        """One spectrum -> MIST input (sub-formula per peak). None if MIST does not know the adduct."""
        adduct = MIST_ADDUCT_ALIAS.get(spectrum["adduct"], spectrum["adduct"])
        if adduct not in MIST_ADDUCT_SHIFT:
            return None
        if formula_string not in subset_cache:
            subset_cache[formula_string] = get_all_subsets(formula_string)     # (dense sub-formulas, masses)
        sub_vectors, sub_masses = subset_cache[formula_string]
        ion_masses = sub_masses + MIST_ADDUCT_SHIFT[adduct]

        best = {}                            # sub-formula index -> highest intensity of a peak matched to it
        for mz, intensity in zip(spectrum["mz"], spectrum["intensity"]):
            tolerance = max(float(mz) * 10e-6, 0.002)
            errors = np.abs(ion_masses - float(mz))
            index = int(errors.argmin())
            if errors[index] <= tolerance:
                best[index] = max(best.get(index, 0.0), float(intensity))
        if len(best) == 0:
            return None
        chosen = sorted(best, key=lambda i: -best[i])[:MIST_MAX_PEAKS]
        intensities = np.array([best[i] for i in chosen])
        intensities = intensities / intensities.max()
        ion_index = MIST_ION_LST.index(adduct)
        form_vec = [sub_vectors[i] for i in chosen] + [formula_to_dense(formula_string)]   # last = the whole molecule
        return {
            "form_vec": np.array(form_vec, dtype=np.float32),
            "intens": np.array(list(intensities) + [1.0], dtype=np.float32),
            "types": np.array([0] * len(chosen) + [3]),            # 0 = fragment peak, 3 = molecule (cls) token
            "ion_vec": np.array([ion_index] * (len(chosen) + 1), dtype=np.float32),
        }

    def mist_batch(peak_lists):
        """Pad a list of MIST inputs into one batch (same keys as MIST's own collate function)."""
        n = [len(p["types"]) for p in peak_lists]
        L = max(n)
        B = len(peak_lists)
        form_vec = np.zeros((B, L, peak_lists[0]["form_vec"].shape[1]), dtype=np.float32)
        intens = np.zeros((B, L), dtype=np.float32)
        types = np.zeros((B, L), dtype=np.int64)
        ion_vec = np.zeros((B, L), dtype=np.float32)
        for b, p in enumerate(peak_lists):
            form_vec[b, : n[b]] = p["form_vec"]
            intens[b, : n[b]] = p["intens"]
            types[b, : n[b]] = p["types"]
            ion_vec[b, : n[b]] = p["ion_vec"]
        batch = {"form_vec": form_vec, "intens": intens, "types": types, "ion_vec": ion_vec,
                 "num_peaks": np.array(n, dtype=np.int64), "instruments": np.zeros(B, dtype=np.float32)}
        return {k: torch.from_numpy(v).to(DEVICE) for k, v in batch.items()}

    @torch.no_grad()
    def mist_fingerprints(mist_model, records):
        """inchikey14 -> 2048-bit probability tensor [1, 2048]; molecules MIST cannot read are left out."""
        out = {}
        for record in records:
            peak_lists = [mist_peak_list(s, record["formula"]) for s in spectra_of_key[record["inchikey14"]]]
            peak_lists = [p for p in peak_lists if p is not None]
            if len(peak_lists) == 0:
                continue
            probabilities_4096, _ = mist_model(mist_batch(peak_lists))          # [n_spectra, 4096]
            p = probabilities_4096.float().mean(dim=0)                           # average over the spectra
            p_2048 = 1.0 - (1.0 - p[:2048]) * (1.0 - p[2048:])                   # fold: bit i OR bit i+2048
            if getattr(CFG, "MIST_BINARIZE", False):
                p_2048 = (p_2048 > 0.5).float()
            out[record["inchikey14"]] = p_2048.unsqueeze(0).cpu()
        return out

    def mean_tanimoto(fingerprints, records):
        values = []
        for record in records:
            if record["inchikey14"] not in fingerprints:
                continue
            predicted = fingerprints[record["inchikey14"]][0] > 0.5
            true = graph_of_key[record["inchikey14"]].fingerprint[0] > 0.5
            union = (predicted | true).sum().item()
            values.append((predicted & true).sum().item() / max(union, 1))
        return float(np.mean(values)) if values else 0.0

    mist_choice = {}
    for name, path in CFG.MIST_CHECKPOINTS.items():
        mist_model = load_mist_checkpoint(path, device=DEVICE)
        val_fps = mist_fingerprints(mist_model, val_records)
        test_fps = mist_fingerprints(mist_model, test_records)
        mist_choice[name] = {"val_tanimoto": mean_tanimoto(val_fps, val_records),
                             "test_tanimoto": mean_tanimoto(test_fps, test_records),
                             "val_covered": len(val_fps), "test_covered": len(test_fps), "test_fps": test_fps}
        print(f"MIST {name}: val fingerprint Tanimoto {mist_choice[name]['val_tanimoto']:.3f} "
              f"(test {mist_choice[name]['test_tanimoto']:.3f}) | MIST could read "
              f"{len(val_fps)}/{len(val_records)} val, {len(test_fps)}/{len(test_records)} test molecules")
        del mist_model
        torch.cuda.empty_cache()

    best_name = max(mist_choice, key=lambda k: mist_choice[k]["val_tanimoto"])     # chosen on VAL only
    MIST_TEST_FPS = mist_choice[best_name]["test_fps"]
    print(f"-> using MIST '{best_name}' (best on val). Test molecules MIST cannot read "
          f"({len(test_records) - len(MIST_TEST_FPS)}) keep our own fingerprint.")
    with open(os.path.join(CFG.OUTPUT_DIR, "mist_choice.json"), "w") as f:
        json.dump({k: {kk: vv for kk, vv in v.items() if kk != "test_fps"} for k, v in mist_choice.items()}
                  | {"chosen": best_name}, f, indent=2)

    def MIST_OVERRIDE(record):
        return MIST_TEST_FPS.get(record["inchikey14"])      # None -> our own fingerprint is used
else:
    print("MIST: not used in this job")
