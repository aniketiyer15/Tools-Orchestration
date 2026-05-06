#!/usr/bin/env python

import logging
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.preprocessing import RobustScaler
from sklearn.feature_selection import VarianceThreshold
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import FitFailedWarning
from sklearn.pipeline import make_pipeline
from sksurv.linear_model import CoxnetSurvivalAnalysis, CoxPHSurvivalAnalysis
from sksurv.preprocessing import OneHotEncoder
from sksurv.nonparametric import kaplan_meier_estimator
from sksurv.compare import compare_survival
from sksurv.util import Surv
from boruta import BorutaPy
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test, multivariate_logrank_test
from lifelines.plotting import add_at_risk_counts
import warnings
import argparse

logger = logging.getLogger("survival")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")

def remove_correlated_features(df, threshold):
    corr_matrix = pd.DataFrame(np.corrcoef(df.values, rowvar=False),
                               columns=df.columns).abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [col for col in upper.columns if any(upper[col] > threshold)]
    return df.drop(to_drop, axis=1)

def get_discriminative_features(view_features, var_thresh, random_state):
    y = view_features['event']
    X = view_features.drop(['slide_id','event','time'], axis=1)
    scaler = RobustScaler()
    Xs = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)
    Xs = remove_correlated_features(Xs, threshold=0.85)
    sel = VarianceThreshold(threshold=var_thresh)
    Xs = Xs[Xs.columns[sel.fit(Xs).get_support(indices=True)]]
    rf = RandomForestClassifier(n_jobs=-1, class_weight='balanced',
                                max_depth=5, random_state=random_state)
    feat_selector = BorutaPy(rf, n_estimators='auto', perc=98,
                             alpha=0.05, two_step=False, verbose=0,
                             random_state=random_state)
    feat_selector.fit(Xs.values, y)
    sel_feats = Xs.columns[feat_selector.support_].to_list()
    Xd = pd.DataFrame(scaler.fit_transform(Xs[sel_feats].values),
                      columns=sel_feats)
    return Xd

def get_hr_and_pval(threshold, scores, survlabel):
    labels = np.array([1 if s > threshold else 0 for s in scores])
    surv_probs, surv_times = [], []
    for g in np.unique(labels):
        idx = np.where(labels==g)
        t, p = kaplan_meier_estimator(survlabel['event'][idx],
                                      survlabel['time'][idx])
        surv_times.append(t); surv_probs.append(p)
    tstat, pval, *_ = compare_survival(survlabel, labels, return_stats=True)
    return tstat, pval

def plot_coefficients(coefs, n_highlight, save_path):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    _, ax = plt.subplots(figsize=(9,6))
    alphas = coefs.columns
    for row in coefs.itertuples():
        ax.semilogx(alphas, row[1:], ".-", label=row.Index)
    alpha0 = alphas.min()
    top = coefs.loc[:,alpha0].abs().sort_values().tail(n_highlight)
    for feat in top.index:
        ax.text(alpha0, coefs.loc[feat,alpha0], feat+"   ",
                horizontalalignment="right", verticalalignment="center")
    ax.yaxis.tick_right()
    ax.grid(True)
    ax.set_xlabel("alpha"); ax.set_ylabel("coefficient")
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()

def plot_km_curve_lifelines(data_df, data_stats, figure_save_path, title_str):
    os.makedirs(os.path.dirname(figure_save_path), exist_ok=True) 
    cmap = plt.cm.get_cmap
    hr_shade = cmap('Reds')(0.75)
    lr_shade = cmap('Blues')(0.75)
    fig, ax = plt.subplots(1,1,figsize=(13,10))
    for group, shade, label in [(1, hr_shade, 'High Risk'),
                                (0, lr_shade, 'Low Risk')]:
        sub = data_df[data_df['risk_group']==group]
        kmf = KaplanMeierFitter()
        kmf.fit(sub['time'], sub['event'], label=label)
        kmf.plot_survival_function(ax=ax, color=shade, lw=2)
    p, hr, lo, hi = data_stats
    stats_txt = f'p: {p:.2E}\nHR: {hr:.2f} [95% CI: {lo:.2f}-{hi:.2f}]'
    ax.set_title(title_str, fontsize=20)
    ax.set_xlabel('Time (Months)', fontsize=18)
    ax.set_ylabel('Survival Probability', fontsize=18)
    ax.text(0.03,0.1, stats_txt, transform=ax.transAxes, fontsize=16)
    add_at_risk_counts(*[KaplanMeierFitter().fit(
        data_df[data_df['risk_group']==g]['time'],
        data_df[data_df['risk_group']==g]['event']
    ) for g in (1,0)], ax=ax, fontsize=16)
    ax.legend(fontsize=18)
    plt.tight_layout()
    plt.savefig(figure_save_path, bbox_inches="tight")
    plt.close()

def run_pipeline(
    train_csv,
    holdout_csv,
    correlation_threshold,
    var_thresh,
    random_state,
    n_iters,
    num_features,
    percentile,
    test_size,
    output_dir
):
    # set warnings
    warnings.simplefilter("ignore", UserWarning)
    warnings.simplefilter("ignore", FitFailedWarning)
    warnings.simplefilter("ignore", RuntimeWarning)

    # load & preprocess training
    train_df = pd.read_csv(train_csv).dropna()
    if 'fold_0' in train_df.columns:
        train_df = train_df.drop(columns=['fold_0'])
    bootstrap_metrics = pd.DataFrame()

    for i in range(n_iters):
        try:
            seed = np.random.randint(1,5000)
            tr, val = train_test_split(
                train_df, test_size=test_size, random_state=seed,
                stratify=train_df['event']
            )
            X_tr = tr.drop(['slide_id','event','time'],axis=1).reset_index(drop=True)
            y_tr = tr[['slide_id','event','time']].reset_index(drop=True)
            X_val = val.drop(['slide_id','event','time'],axis=1).reset_index(drop=True)
            y_val = val[['slide_id','event','time']].reset_index(drop=True)
            scaler = RobustScaler(unit_variance=True)
            X_tr = pd.DataFrame(scaler.fit_transform(X_tr), columns=X_tr.columns)
            X_val = pd.DataFrame(scaler.transform(X_val), columns=X_val.columns)
            sel = VarianceThreshold(threshold=var_thresh).fit(X_tr)
            X_tr = X_tr[X_tr.columns[sel.get_support(indices=True)]]
            X_val = X_val[X_tr.columns]
            X_tr = remove_correlated_features(X_tr, correlation_threshold)
            X_val = X_val[X_tr.columns]
            y_tr_s = Surv.from_dataframe('event','time',y_tr)
            y_val_s = Surv.from_dataframe('event','time',y_val)

            # CoxNet + CV
            pipe = make_pipeline(
                CoxnetSurvivalAnalysis(l1_ratio=0.95, fit_baseline_model=True)
            )
            alphas0 = make_pipeline(
                CoxnetSurvivalAnalysis(l1_ratio=0.95, alpha_min_ratio=0.01,
                                      max_iter=10, fit_baseline_model=True)
            ).fit(X_tr, y_tr_s).named_steps['coxnetsurvivalanalysis'].alphas_
            cv = KFold(n_splits=2, shuffle=True, random_state=random_state)
            gcv = GridSearchCV(
                pipe,
                param_grid={"coxnetsurvivalanalysis__alphas":[[a] for a in alphas0]},
                cv=cv, error_score=0.5, n_jobs=1
            ).fit(X_tr, y_tr_s)
            best = gcv.best_estimator_.named_steps['coxnetsurvivalanalysis']
            C_val = gcv.score(X_val, y_val_s)
            scores = gcv.predict(X_val)
            events, times = y_val['event'].values.astype(bool), y_val['time'].values
            hr_med, pv_med = get_hr_and_pval(np.median(scores), scores, y_val_s)
            hr_mean, pv_mean = get_hr_and_pval(np.mean(scores), scores, y_val_s)

            coefs = pd.DataFrame(best.coef_, index=X_tr.columns, columns=['coefficient'])
            non_zero = coefs['coefficient'].astype(bool).sum()
            nz_feats = coefs.query("coefficient!=0")
            order = nz_feats.abs().sort_values('coefficient').index

            temp = pd.DataFrame({
                'Seed': seed,
                'Test_Cindex': C_val,
                'Test_pval_mean': pv_mean,
                'Hazard_ratio_mean': hr_mean,
                'Test_pval_median': pv_med,
                'Hazard_ratio_median': hr_med,
                'Nonzero_features_count': non_zero,
                'Nonzero_features': [order.tolist()],
                'Nonzero_features_coefs': [nz_feats['coefficient'].tolist()]
            })
            bootstrap_metrics = pd.concat([bootstrap_metrics, temp], ignore_index=True)

            if (i+1) % 5 == 0:
                logger.info("Iteration %d completed", i + 1)

        except Exception as e:
            logger.warning("Iteration %d failed: %s", i + 1, e)
            continue

    # feature frequency & strength
    freq, strength = {}, {}
    for feats, coefs in zip(bootstrap_metrics['Nonzero_features'],
                            bootstrap_metrics['Nonzero_features_coefs']):
        for f, c in zip(feats, np.abs(coefs)):
            freq[f] = freq.get(f,0) + 1
            strength[f] = strength.get(f,0) + c
    df_freq = pd.DataFrame.from_dict(freq,    orient='index', columns=['count'])
    df_str  = pd.DataFrame.from_dict(strength,orient='index', columns=['coefficient'])
    feat_df = df_freq.merge(df_str, left_index=True, right_index=True)
    feat_df['feature_score'] = feat_df['count'] * feat_df['coefficient'] / n_iters
    feat_df = feat_df.sort_values('feature_score', ascending=False)

    # holdout
    hold = pd.read_csv(holdout_csv).dropna()
    # drop the fold_0 column if it exists
    if 'fold_0' in hold.columns:
        hold = hold.drop(columns=['fold_0'])
        
    X_tr_f = feat_df.index[:num_features]
    X_train = feat_df.loc[X_tr_f].index
    X_hold = hold[X_tr_f].reset_index(drop=True)

    # scale & filter
    scaler = RobustScaler(unit_variance=True)
    X_train = pd.DataFrame(scaler.fit_transform(
        train_df[X_tr_f].reset_index(drop=True)
    ), columns=X_tr_f)
    X_hold = pd.DataFrame(scaler.transform(X_hold), columns=X_tr_f)
    sel = VarianceThreshold(threshold=var_thresh).fit(X_train)
    X_train = X_train[X_train.columns[sel.get_support(indices=True)]]
    X_hold  = X_hold [X_train.columns]
    X_train = remove_correlated_features(X_train, correlation_threshold)
    X_hold  = X_hold[X_train.columns]

    y_tr = Surv.from_dataframe('event','time', train_df[['event','time']])
    y_hold= Surv.from_dataframe('event','time', hold[['event','time']])

    # CoxPH coefficient path
    alphas = 10.0 ** np.linspace(-4,4,50)
    coefs = {}
    cph = CoxPHSurvivalAnalysis()
    for a in alphas:
        cph.set_params(alpha=a)
        cph.fit(X_train, y_tr)
        coefs[round(a,5)] = cph.coef_
    coef_df = pd.DataFrame(coefs, index=X_train.columns)      # rows = features, cols = alphas
    coef_df = coef_df.reindex(sorted(coef_df.columns), axis=1) # make sure alpha columns are in ascending order
    plot_coefficients(coef_df, n_highlight=5,
        save_path=os.path.join(output_dir, 'C_index_vs_alpha.png')
    )

    # TopFeatures plot
    nz = coef_df.loc[:, alphas.min()].abs().sort_values().tail(5).index
    plot_coefficients(coef_df.loc[nz], n_highlight=5,
        save_path=os.path.join(output_dir, 'TopFeatures.png')
    )

    # Fit CoxNet on full training & evaluate holdout
    pipe = make_pipeline(
        CoxnetSurvivalAnalysis(l1_ratio=0.95, fit_baseline_model=True)
    )
    coxnet = pipe.fit(X_train, y_tr)
    C_hold = coxnet.score(X_hold, y_hold)
    print(f'C-index on Holdout: {C_hold:.3f}')

    # build lifelines tables & curves
    train_scores = coxnet.predict(X_train)
    hold_scores  = coxnet.predict(X_hold)
    thresh = np.percentile(train_scores, percentile)
    train_lab = (train_scores > thresh).astype(int)
    hold_lab  = (hold_scores  > thresh).astype(int)

    df_train = pd.DataFrame({
        'time': train_df['time'], 'event': train_df['event'],
        'risk_group': train_lab, 'risk_score': train_scores
    })
    df_hold = pd.DataFrame({
        'time': hold['time'], 'event': hold['event'],
        'risk_group': hold_lab, 'risk_score': hold_scores
    })

    # log‐rank tests & HR
    lr = logrank_test(df_hold[df_hold['risk_group']==0]['time'],
                      df_hold[df_hold['risk_group']==1]['time'],
                      df_hold[df_hold['risk_group']==0]['event'],
                      df_hold[df_hold['risk_group']==1]['event'])
    mv = multivariate_logrank_test(df_hold['time'],
                                   df_hold['risk_group'],
                                   df_hold['event'])
    print(lr.print_summary(), mv)

    # lifelines CPH summaries
    cph_tr = CoxPHFitter().fit(df_train, 'time', 'event', show_progress=False)
    stats_tr = cph_tr.summary.iloc[0]
    train_stats = (mv.p_value,
                   stats_tr['exp(coef)'],
                   stats_tr['exp(coef) lower 95%'],
                   stats_tr['exp(coef) upper 95%'])

    cph_hd = CoxPHFitter().fit(df_hold, 'time', 'event', show_progress=False)
    stats_hd = cph_hd.summary.iloc[0]
    hold_stats = (mv.p_value,
                  stats_hd['exp(coef)'],
                  stats_hd['exp(coef) lower 95%'],
                  stats_hd['exp(coef) upper 95%'])

    # KM plots
    os.makedirs(output_dir, exist_ok=True)
    plot_km_curve_lifelines(df_train, train_stats,
        os.path.join(output_dir, 'KM_curve_training.png'),
        f'KM Curve: Training Set (N={len(df_train)})'
    )
    plot_km_curve_lifelines(df_hold, hold_stats,
        os.path.join(output_dir, 'KM_curve_holdout.png'),
        f'KM Curve: Holdout Set (N={len(df_hold)})'
    )

if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Run survival‐analysis pipeline with CoxNet & CoxPH"
    )
    p.add_argument("--train_csv",        required=True,
                   help="training CSV path")
    
    p.add_argument("--holdout_csv",      required=True,
                   help="holdout CSV path")
    p.add_argument("--output_dir",       required=True,
                   help="where to save plots & outputs")
    p.add_argument("--n_iters",    type=int,   default=30,
                   help="number of bootstrap iterations")
    p.add_argument("--var_thresh", type=float, default=0.05,
                   help="VarianceThreshold threshold")
    p.add_argument("--corr_thresh",type=float, default=0.9,
                   help="correlation threshold for feature dropping")
    p.add_argument("--random_state",type=int,  default=108,
                   help="random seed for reproducibility")
    p.add_argument("--num_features",type=int,  default=10,
                   help="top N features to keep for holdout")
    p.add_argument("--percentile", type=int,  default=50,
                   help="percentile threshold for risk groups")
    p.add_argument("--test_size",  type=float, default=0.3,
                   help="validation set size fraction")
    args = p.parse_args()
    run_pipeline(
        train_csv=args.train_csv,
        holdout_csv=args.holdout_csv,
        correlation_threshold=args.corr_thresh,
        var_thresh=args.var_thresh,
        random_state=args.random_state,
        n_iters=args.n_iters,
        num_features=args.num_features,
        percentile=args.percentile,
        test_size=args.test_size,
        output_dir=args.output_dir
    )

