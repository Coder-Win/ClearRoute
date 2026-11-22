import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD

STRUCT_TABLE_PATH = Path("data/processed/structural_feature_table.parquet")
SEMANTIC_85K_PARQUET = Path("data/processed/us_accidents_semantic_features_85k.parquet")
SEMANTIC_85K_CSV = Path("data/processed/us_accidents_semantic_features_85k.csv")
EMBEDDING_85K_PATH = Path("data/processed/us_accidents_embeddings_85k.parquet")
EMBEDDING_OLD_PATH = Path("data/processed/us_accidents_embeddings.parquet")
FUSED_TABLE_OUT_PATH = Path("data/processed/fused_multimodal_table.parquet")


def build_85k_semantic_groups(df_sem: pd.DataFrame) -> pd.DataFrame:
    """
    Cleans the 45-column 85k semantic schema and builds Stage 2 Semantic Feature Groups
    (Incident-type tags & Severity-related tags).
    """
    df_sem = df_sem.copy()

    # Narrative / raw JSON text is not a semantic tag. Drop it so it can never
    # become a numeric feature; the narrative is already in the emb_ block.
    TEXT_LIKE = {"description", "values_json", "attempts_json"}
    df_sem = df_sem.drop(columns=[c for c in df_sem.columns if c.lower() in TEXT_LIKE])

    non_id_cols = [c for c in df_sem.columns if c != "ID"]
    drop_cols = []
    for c in non_id_cols:
        if df_sem[c].dtype == "bool":
            df_sem[c] = df_sem[c].astype(int)
        elif df_sem[c].dtype == "object" or str(df_sem[c].dtype) == "category":
            s_lower = df_sem[c].astype(str).str.lower().str.strip()
            mapped = s_lower.map({"1": 1, "0": 0, "true": 1, "false": 0, "yes": 1, "no": 0, "1.0": 1, "0.0": 0})
            if mapped.notna().mean() > 0.5:
                df_sem[c] = mapped.fillna(0).astype(int)
            else:
                drop_cols.append(c)   # free text, not a tag: drop
        else:
            df_sem[c] = pd.to_numeric(df_sem[c], errors="coerce").fillna(0)

    if drop_cols:
        print(f"[Stage 3] Dropped non-tag text columns from semantic block: {drop_cols}")
        df_sem = df_sem.drop(columns=drop_cols)
        non_id_cols = [c for c in df_sem.columns if c != "ID"]


    type_keywords = ["incident_type__", "heavy_vehicle", "rollover", "debris", "fire", "disabled_vehicle", "spill"]
    type_cols = [c for c in non_id_cols if any(k in c for k in type_keywords) and "unknown" not in c]

    sev_keywords = [
        "injury", "lanes_blocked", "full_road_blockage", "ramp_involvement",
        "hazardous_material", "specialized_recovery", "emergency_response"
    ]
    sev_cols = [c for c in non_id_cols if any(k in c for k in sev_keywords) and "unknown" not in c and c not in type_cols]

    df_sem["incident_type_group_score"] = df_sem[type_cols].sum(axis=1) if type_cols else 0
    df_sem["severity_group_score"] = df_sem[sev_cols].sum(axis=1) if sev_cols else 0

    unknown_cols = [c for c in non_id_cols if "unknown" in c or "uncertainty" in c]
    df_sem["uncertainty_group_score"] = df_sem[unknown_cols].sum(axis=1) if unknown_cols else 0

    return df_sem


def load_or_build_85k_embeddings(df_struct_aligned: pd.DataFrame) -> pd.DataFrame:
    """
    Ensures embeddings cover all 85k aligned IDs instead of dropping 83k rows
    due to intersecting with the old 10k embedding file.
    """
    target_ids = set(df_struct_aligned["ID"])

    for cand_path in [EMBEDDING_85K_PATH, EMBEDDING_OLD_PATH]:
        if cand_path.exists():
            df_emb = pd.read_parquet(cand_path)
            df_emb["ID"] = df_emb["ID"].astype(str)
            overlap = len(target_ids & set(df_emb["ID"]))
            if overlap >= int(0.85 * len(target_ids)):
                print(f"[Stage 3] Loaded matching 85k embeddings from {cand_path} ({overlap:,} overlapping IDs).")
                emb_non_id = [c for c in df_emb.columns if c != "ID"]
                if len(emb_non_id) == 1 and isinstance(df_emb[emb_non_id[0]].iloc[0], (list, np.ndarray)):
                    raw_vecs = np.vstack(df_emb[emb_non_id[0]].values).astype(np.float32)
                    emb_expanded = pd.DataFrame(raw_vecs, columns=[f"d{i}" for i in range(raw_vecs.shape[1])])
                    df_emb = pd.concat([df_emb[["ID"]], emb_expanded], axis=1)
                return df_emb

    print(f"[Stage 3] Existing embedding file only matched a small subset. Generating 64-d Narrative Embeddings for all {len(df_struct_aligned):,} rows...")
    texts = df_struct_aligned["Description"].fillna("traffic incident").astype(str).tolist()
    vec = TfidfVectorizer(max_features=4096, ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
    X_tfidf = vec.fit_transform(texts)
    svd = TruncatedSVD(n_components=64, random_state=42)
    emb_mat = svd.fit_transform(X_tfidf).astype(np.float32)

    df_emb = pd.DataFrame(emb_mat, columns=[f"d{i}" for i in range(emb_mat.shape[1])])
    df_emb.insert(0, "ID", df_struct_aligned["ID"].values)
    df_emb.to_parquet(EMBEDDING_85K_PATH, index=False)
    print(f"[Stage 3] Saved 85k embeddings ({len(df_emb):,} rows) to {EMBEDDING_85K_PATH}")
    return df_emb


def main():
    if not STRUCT_TABLE_PATH.exists():
        raise FileNotFoundError(f"Missing {STRUCT_TABLE_PATH}. Run Phase 0 script first!")

    print(f"[Stage 3] Loading structural feature table from {STRUCT_TABLE_PATH}...")
    df_struct = pd.read_parquet(STRUCT_TABLE_PATH)
    df_struct["ID"] = df_struct["ID"].astype(str)

    if SEMANTIC_85K_PARQUET.exists():
        print(f"[Stage 3] Loading 85k Semantic features from {SEMANTIC_85K_PARQUET}...")
        df_sem = pd.read_parquet(SEMANTIC_85K_PARQUET)
    elif SEMANTIC_85K_CSV.exists():
        print(f"[Stage 3] Loading 85k Semantic features from {SEMANTIC_85K_CSV}...")
        df_sem = pd.read_csv(SEMANTIC_85K_CSV)
    else:
        raise FileNotFoundError("Could not find us_accidents_semantic_features_85k.parquet or .csv in data/processed/!")

    df_sem["ID"] = df_sem["ID"].astype(str)

    # First align Structural and 85k Semantic tables on ID
    common_struct_sem = set(df_struct["ID"]) & set(df_sem["ID"])
    print(f"[Stage 3] Matched {len(common_struct_sem):,} incidents between Structural and 85k Semantic tables.")

    df_struct = df_struct[df_struct["ID"].isin(common_struct_sem)].drop_duplicates("ID").sort_values("ID").reset_index(drop=True)
    df_sem = df_sem[df_sem["ID"].isin(common_struct_sem)].drop_duplicates("ID").sort_values("ID").reset_index(drop=True)

    # Load or generate 85k embeddings covering all matched IDs
    df_emb = load_or_build_85k_embeddings(df_struct)

    common_ids = set(df_struct["ID"]) & set(df_sem["ID"]) & set(df_emb["ID"])
    df_struct = df_struct[df_struct["ID"].isin(common_ids)].drop_duplicates("ID").sort_values("ID").reset_index(drop=True)
    df_sem = df_sem[df_sem["ID"].isin(common_ids)].drop_duplicates("ID").sort_values("ID").reset_index(drop=True)
    df_emb = df_emb[df_emb["ID"].isin(common_ids)].drop_duplicates("ID").sort_values("ID").reset_index(drop=True)

    df_sem = build_85k_semantic_groups(df_sem)

    raw_tab_q = df_struct["raw_tabular_completeness"].values if "raw_tabular_completeness" in df_struct.columns else np.ones(len(df_struct))
    meta_cols = ["ID", "duration", "raw_duration_mins", "censor_flag", "split", "Description", "Start_Time", "End_Time", "raw_tabular_completeness"]
    meta_df = df_struct[[c for c in meta_cols if c in df_struct.columns]].copy()
    raw_struct_feature_cols = [c for c in df_struct.columns if c not in meta_cols and c != "Source"]

    for col in raw_struct_feature_cols:
        if df_struct[col].dtype == "bool":
            df_struct[col] = df_struct[col].astype(int)
        elif df_struct[col].dtype == "object" or str(df_struct[col].dtype) == "category":
            if col in ["Street", "City", "County", "State", "Weather_Condition"]:
                freq = df_struct[col].value_counts(normalize=True)
                df_struct[col] = df_struct[col].map(freq).fillna(0.0).astype(float)
            else:
                df_struct[col] = pd.factorize(df_struct[col])[0]
        df_struct[col] = pd.to_numeric(df_struct[col], errors="coerce").fillna(df_struct[col].median())

    print("[Stage 3] Assigning Modality Prefixes (struct_, sem_, emb_)...")
    df_struct_prefixed = df_struct[raw_struct_feature_cols].rename(columns={c: f"struct_{c}" for c in raw_struct_feature_cols})
    df_sem_prefixed = df_sem.drop(columns=["ID"], errors="ignore").rename(columns={c: f"sem_{c}" for c in df_sem.columns if c != "ID"})
    df_emb_prefixed = df_emb.drop(columns=["ID"], errors="ignore").rename(columns={c: f"emb_{c}" for c in df_emb.columns if c != "ID"})

    df_fused = pd.concat([meta_df, df_struct_prefixed, df_sem_prefixed, df_emb_prefixed], axis=1)

    print("[Stage 3] Computing Quality Signals (gate_q_tabular, gate_q_text_len, gate_q_semantic_density)...")
    df_fused["gate_q_tabular"] = raw_tab_q
    log_len = np.log1p(df_fused["Description"].fillna("").astype(str).str.len())
    df_fused["gate_q_text_len"] = (log_len - log_len.min()) / (log_len.max() - log_len.min() + 1e-8)

    sem_num_df = df_sem_prefixed.apply(pd.to_numeric, errors="coerce")
    binary_sem_cols = [c for c in sem_num_df.columns
                       if "unknown" not in c and "score" not in c
                       and set(sem_num_df[c].dropna().unique()) <= {0, 1}]
    if binary_sem_cols:
        # fraction of the extracted tag columns that fired for this incident
        df_fused["gate_q_semantic_density"] = sem_num_df[binary_sem_cols].fillna(0).mean(axis=1)
    else:
        df_fused["gate_q_semantic_density"] = 0.5
    assert df_fused["gate_q_semantic_density"].between(0, 1).all(), "density must be a fraction in [0,1]"
    print(f"[Stage 3] semantic density = mean over {len(binary_sem_cols)} binary tag columns; "
          f"dataset mean = {df_fused['gate_q_semantic_density'].mean():.3f}")

    # Strict 70/10/10/10 chronological split on the aligned 85k dataset
    df_fused = df_fused.sort_values("Start_Time").reset_index(drop=True)
    n = len(df_fused)
    t_cut, v_cut, c_cut = int(n * 0.70), int(n * 0.80), int(n * 0.90)
    splits = np.empty(n, dtype=object)
    splits[:t_cut] = "train"
    splits[t_cut:v_cut] = "val"
    splits[v_cut:c_cut] = "cal"
    splits[c_cut:] = "test"
    df_fused["split"] = splits

    df_fused.to_parquet(FUSED_TABLE_OUT_PATH, index=False)
    print(f"[Success] Saved 85k Fused Multimodal Table ({len(df_fused):,} rows, {df_fused.shape[1]} columns) to {FUSED_TABLE_OUT_PATH}")


if __name__ == "__main__":
    main()