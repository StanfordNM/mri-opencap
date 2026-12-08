# Creates data/derived/mri_opencap_wide.csv: wide data frame with one row per participant
# by merging demographics, MuscleMap fat fraction and volume per muscle and side, and OpenCap features.

# To run: python src/create_wide_df.py

from pathlib import Path
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
NON_MUSCLE = {"ilium", "sacrum", "femur", "tibia", "fibula"}
DROP_MUSCLES = {"lattisimus_dorsi"}
MIN_NON_NULL = 15

# ---------------------------------------

def load_musclemap(participant_id):
    # read one *_dixon_metrics.csv into long format: muscle, side, fat_pct, vol_ml
    df = pd.read_csv(DATA / "mri" / participant_id / "0" / f"{participant_id}_0_dixon_metrics.csv")
    name = df["Anatomy"].str.lower().str.strip()
    side = name.str.extract(r" (left|right|no side)$", expand=False)
    return pd.DataFrame({
        "participant_id": participant_id,
        "muscle": name.str.replace(r" (left|right|no side)$", "", regex=True).str.replace(" ", "_"),
        "side": side.str.replace("no side", "mid"),
        "fat_pct": df["Fat (%)"],
        "vol_ml": df["Volume (ml)"],
    })
    
# ---------------------------------------

def build_musclemap_wide(participants):
    musclemap_long = pd.concat([load_musclemap(p) for p in participants["participant_id"]], ignore_index=True)
    musclemap_long = musclemap_long[~musclemap_long["muscle"].isin(NON_MUSCLE | DROP_MUSCLES)]
    assert not musclemap_long.duplicated(["participant_id", "muscle", "side"]).any()

    # normalize volume by height^2 (ml / m^2)
    height = participants.set_index("participant_id")["height_m"]
    musclemap_long["vol_ml_m2"] = musclemap_long["vol_ml"] / musclemap_long["participant_id"].map(height) ** 2

    # one row per participant, one column per muscle, side and metric
    musclemap_long["muscle_side"] = musclemap_long["muscle"] + "_" + musclemap_long["side"]
    wide = musclemap_long.pivot(index="participant_id", columns="muscle_side", values=["fat_pct", "vol_ml_m2"])
    wide.columns = [f"{muscle_side}__{metric}" for metric, muscle_side in wide.columns]
    wide = wide[sorted(wide.columns)]

    # muscles outside the lower-body FOV in most scans
    sparse = wide.columns[wide.notnull().sum() < MIN_NON_NULL]
    print(f"Dropping {len(sparse)} muscle columns with < {MIN_NON_NULL} non-null values:")
    print(sorted({c.split("__")[0] for c in sparse}))
    wide = wide.drop(columns=sparse).reset_index()
    wide.columns.name = None
    return wide

# ---------------------------------------

def main():
    participants = pd.read_csv(DATA / "metadata" / "participant_info.csv")
    opencap_df = (pd.read_csv(DATA / "opencap" / "opencap_features_nmd.csv")
                  .rename(columns={"ID": "participant_id"}).drop(columns="session"))
    print(f"participants: {participants.shape}, opencap_df: {opencap_df.shape}")

    musclemap_wide_df = build_musclemap_wide(participants)
    mri_opencap_wide = (participants.merge(musclemap_wide_df, on="participant_id", how="left", validate="one_to_one")
                        .merge(opencap_df, on="participant_id", how="left", validate="one_to_one")
                        .sort_values("participant_id").reset_index(drop=True))
    print(f"{len(mri_opencap_wide)} participants, {musclemap_wide_df.shape[1] - 1} MuscleMap cols, "
          f"{opencap_df.shape[1] - 1} OpenCap cols")

    out = DATA / "derived" / "mri_opencap_wide.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    mri_opencap_wide.to_csv(out, index=False)
    print(f"Wrote {out}")

# ---------------------------------------

if __name__ == "__main__":
    main()
