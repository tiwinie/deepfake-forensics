import numpy as np
from sklearn.metrics import roc_auc_score

def aucs(df, score_col="score"):
    if df.label.nunique() < 2:
        return dict(frame_auc=np.nan, video_auc=np.nan, n_frames=len(df), n_videos=df.video.nunique())
    v = df.groupby(["dataset", "comp", "video"]).agg(label=("label", "first"), score=(score_col, "mean"))
    return dict(frame_auc=roc_auc_score(df.label, df[score_col]),
                video_auc=roc_auc_score(v.label, v.score), n_frames=len(df), n_videos=len(v))