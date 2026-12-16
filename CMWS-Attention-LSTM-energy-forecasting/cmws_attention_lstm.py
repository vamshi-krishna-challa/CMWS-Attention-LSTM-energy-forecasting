"""CMWS-Attention-LSTM: monthly industrial electricity forecasting (Energies manuscript).

Reproduces the rolling-origin experiment (21 one-month-ahead origins, Jan 2024-Sep 2025, ten seeds),
the three-step recursive forecasts for Oct-Dec 2025, and the paired statistical comparisons
(Tables 4-7 of the manuscript).

Usage
  Command line:  python cmws_attention_lstm.py data1_clean.csv --out results_rerun
                 add --extended for the optional exploratory benchmarks (not reported in the paper)
  Google Colab:  run this file in a cell and upload the monthly CSV when asked.

Input: 48 consecutive monthly records, Jan 2022-Dec 2025, either with columns Date, EnergyUsage,
EnergyCost, or the raw utility export with columns "Billing Month", "Energy Usage (kWh)",
"Energy Cost ($)" (months written like 22-Jan).

Verification (December 2026): a rerun with Python 3.13, NumPy 2.5, PyTorch 2.15, scikit-learn 1.9 and
statsmodels 0.15 reproduced every reported result for the four recurrent models, the paired
comparisons and the recursive forecasts. Only the Holt baseline, whose optimizer depends on the
statsmodels version, differed slightly (MAE 8,587 vs 8,525 kWh).
"""
import argparse, json, platform, shutil, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import Ridge
from sklearn.svm import SVR
from statsmodels.tsa.holtwinters import Holt
import sklearn, statsmodels

class Model(nn.Module):
    def __init__(self, attention):
        super().__init__()
        self.lstm=nn.LSTM(3,48,2,batch_first=True,dropout=.2)
        self.attn=nn.Linear(48,1) if attention else None
        self.dropout=nn.Dropout(.2); self.fc=nn.Linear(48,3)
    def forward(self,x):
        h,_=self.lstm(x)
        c=(h*torch.softmax(self.attn(h),dim=1)).sum(1) if self.attn is not None else h[:,-1]
        return self.fc(self.dropout(c))

def smooth(z):
    return sum(pd.DataFrame(z).rolling(w,min_periods=1).mean().to_numpy() for w in (3,5,7))/3

def sequences(z,y,L):
    return np.stack([z[i-L:i] for i in range(L,len(z))]),y[L:]

def fit(z,attention,smoothed,seed):
    torch.manual_seed(seed); np.random.seed(seed)
    X,Y=sequences(smooth(z) if smoothed else z,z,6)
    X=torch.tensor(X,dtype=torch.float32);Y=torch.tensor(Y,dtype=torch.float32)
    m=Model(attention); opt=torch.optim.Adam(m.parameters(),lr=.001,weight_decay=1e-5)
    m.train()
    for _ in range(400):
        opt.zero_grad(); loss=nn.functional.mse_loss(m(X),Y);loss.backward();opt.step()
    return m.eval()

def predict(m,z,smoothed):
    x=(smooth(z) if smoothed else z)[-6:]
    with torch.no_grad(): return m(torch.tensor(x[None],dtype=torch.float32)).numpy()[0]

def load(path):
    d=pd.read_csv(path).dropna(how='all');d.columns=d.columns.str.strip()
    if 'Billing Month' in d.columns:  # raw utility export, e.g. 22-Jan, "222,790", "$29,500.15"
        d=d.rename(columns={'Billing Month':'Date','Energy Usage (kWh)':'EnergyUsage','Energy Cost ($)':'EnergyCost'})
        d['Date']=pd.to_datetime(d['Date'].astype(str).str.strip(),format='%y-%b')
    d['Date']=pd.to_datetime(d['Date']).dt.to_period('M');d=d.sort_values('Date').reset_index(drop=True)
    d=d.loc[d.Date.between(pd.Period('2022-01','M'),pd.Period('2025-12','M'))].reset_index(drop=True)
    if list(d.Date)!=list(pd.period_range('2022-01','2025-12',freq='M')): raise ValueError('Expected exactly 48 consecutive monthly records Jan 2022–Dec 2025')
    for c in ['EnergyUsage','EnergyCost']: d[c]=pd.to_numeric(d[c].astype(str).str.replace(r'[$,\s]','',regex=True))
    if not np.isfinite(d[['EnergyUsage','EnergyCost']]).all().all() or (d.EnergyUsage<=0).any(): raise ValueError('Invalid values')
    d['Rate']=d.EnergyCost/d.EnergyUsage;return d

def run(d,out):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    a=d[['EnergyUsage','EnergyCost','Rate']].to_numpy();rows=[];terminal=[]
    def record(name,seed,t,pred,scale,group):
        (terminal if group=='terminal' else rows).append(dict(model=name,seed=seed,month=str(d.Date.iloc[t]),actual=a[t,0],prediction=float(pred),naive_scale=scale))
    for t in range(24,46):
        train=a[:t];sc=MinMaxScaler().fit(train);z=sc.transform(train);u=train[:,0];scale=np.abs(np.diff(u)).mean()
        if t<45:
            preds={'Naive':u[-1],'Seasonal naive':u[-12],'Drift':u[-1]+(u[-1]-u[0])/(len(u)-1),'Holt':Holt(u,initialization_method='estimated').fit(optimized=True).forecast(1)[0]}
            for L in (6,12):
                X,Y=sequences(z,z,L);X=X.reshape(len(X),-1);last=z[-L:].reshape(1,-1)
                for name,model in [('Ridge',Ridge(alpha=1)),('SVR',SVR(C=50,gamma='scale',epsilon=.1))]:
                    q=model.fit(X,Y[:,0]).predict(last)[0];preds[name if L==6 else name+'-12']=q/sc.scale_[0]+sc.data_min_[0]
            for name,v in preds.items():record(name,-1,t,v,scale,'rolling')
        for sm in (False,True):
            for att in (False,True):
                name=('CMWS-' if sm else '')+('Attention-' if att else '')+'LSTM'
                if t==45 and not(sm and att):continue
                for seed in range(10):
                    m=fit(z,att,sm,seed)
                    if t<45:record(name,seed,t,sc.inverse_transform(predict(m,z,sm)[None])[0,0],scale,'rolling')
                    else:
                        hist=z.copy()
                        for j in range(45,48):
                            v=predict(m,hist,sm);record(name,seed,j,sc.inverse_transform(v[None])[0,0],scale,'terminal');hist=np.vstack([hist,v])
        print(f'Completed origin {t-23}/22 (training through {d.Date.iloc[t-1]})',flush=True)
    for group,items in [('rolling',rows),('terminal',terminal)]:
        df=pd.DataFrame(items);df.to_csv(out/f'{group}_forecasts.csv',index=False)
        metrics=[]
        for (name,seed),g in df.groupby(['model','seed']):
            e=g.prediction-g.actual;ae=e.abs();metrics.append(dict(model=name,seed=seed,MAE=ae.mean(),RMSE=np.sqrt((e**2).mean()),MAPE=(100*ae/g.actual).mean(),sMAPE=(200*ae/(g.actual.abs()+g.prediction.abs())).mean(),MASE=(ae/g.naive_scale.replace(0,np.nan)).mean(),Bias=e.mean(),MedianAE=ae.median()))
        m=pd.DataFrame(metrics);m.to_csv(out/f'{group}_seed_metrics.csv',index=False);m.drop(columns='seed').groupby('model').agg(['mean','std']).to_csv(out/f'{group}_summary.csv')
    r=pd.DataFrame(rows);r['abs_error']=(r.prediction-r.actual).abs()
    pair=r[r.model.isin(['CMWS-LSTM','CMWS-Attention-LSTM'])].pivot(index=['month','seed'],columns='model',values='abs_error')
    pair['difference']=pair['CMWS-LSTM']-pair['CMWS-Attention-LSTM'];pair.to_csv(out/'paired_absolute_errors.csv')
    print('Attention wins by seed:',int((pair.groupby('seed').difference.mean()>0).sum()),'/10')
    print('Attention wins by origin:',int((pair.groupby('month').difference.mean()>0).sum()),'/21')
    expected=pd.DataFrame({'MAE':[6303,6693],'RMSE':[8581,9331],'MAPE':[3.48,3.71],'sMAPE':[3.41,3.61],'Bias':[1990,3053]},index=['CMWS-Attention-LSTM','CMWS-LSTM'])
    observed=pd.read_csv(out/'rolling_seed_metrics.csv').groupby('model')[list(expected.columns)].mean().loc[expected.index]
    pd.concat({'reported_rounded':expected,'recomputed':observed,'difference':observed-expected},axis=1).to_csv(out/'manuscript_comparison.csv')
    (out/'environment.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,torch=torch.__version__,sklearn=sklearn.__version__,statsmodels=statsmodels.__version__),indent=2))

def forecast_experiment(csv_path,output_dir='rerun_results'):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True);d=load(csv_path);run(d,out)
    return out


# Statistical validation (same protocol as manuscript)
import argparse
import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.diagnostic import acorr_ljungbox
from pathlib import Path

def statistical_analysis(data, forecasts, out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    d=load(data);d['month']=d.Date.astype(str)
    f=pd.read_csv(forecasts); actual=f.month.map(d.set_index('month').EnergyUsage)
    if not np.allclose(actual,f.actual) or f.duplicated(['model','seed','month']).any():
        raise ValueError('Actual values do not match dataset or duplicate predictions exist.')
    if not np.isfinite(f[['actual','prediction']]).all().all():
        raise ValueError('Nonfinite forecasts.')
    f['loss']=(f.prediction-f.actual).abs();f['residual']=f.prediction-f.actual
    l=f.pivot_table(index='month',columns='model',values='loss').sort_index()
    if l.isna().any().any() or list(l.index)!=list(pd.period_range('2024-01','2025-09',freq='M').astype(str)):
        raise ValueError('Incomplete or unaligned rolling forecasts.')
    p='CMWS-Attention-LSTM'; n=len(l); rng=np.random.default_rng(2026); rows=[]
    # Circular moving-block bootstrap; same resampled months for all models.
    idx={b:(rng.integers(0,n,size=(10000,int(np.ceil(n/b))))[:,:,None]+np.arange(b)).reshape(10000,-1)[:,:n]%n for b in (2,3,4)}
    for m in l.columns.drop(p):
        x=(l[m]-l[p]).to_numpy(); mean=x.mean(); z=x-mean
        # Bartlett HAC bandwidth 2, exploratory asymptotic DM statistic.
        v=np.dot(z,z)/n
        for k in (1,2):v+=2*(1-k/3)*np.dot(z[k:],z[:-k])/n
        stat=mean/np.sqrt(v/n)*np.sqrt((n-1)/n) if v>0 else np.nan
        row=dict(baseline=m,months=n,baseline_MAE=l[m].mean(),proposed_MAE=l[p].mean(),MAE_gain=mean,relative_gain_pct=100*mean/l[m].mean(),wins=int((x>0).sum()),DM_HAC2_HLN=stat,p_raw=2*student_t.sf(abs(stat),n-1))
        for b,i in idx.items():row[f'CI{b}_low'],row[f'CI{b}_high']=np.quantile(x[i].mean(axis=1),[.025,.975])
        rows.append(row)
    r=pd.DataFrame(rows);r['p_Holm']=np.nan; valid=r.p_raw.notna(); r.loc[valid,'p_Holm']=multipletests(r.loc[valid,'p_raw'],method='holm')[1] if valid.any() else np.nan;r.to_csv(out/'statistical_comparisons.csv',index=False)
    l.to_csv(out/'monthly_mean_absolute_losses.csv')
    residual=f.pivot_table(index='month',columns='model',values='residual'); residual.to_csv(out/'monthly_mean_residuals.csv')
    pd.DataFrame([dict(model=m,lag=3,p_value=acorr_ljungbox(residual[m],lags=[3],return_df=True).lb_pvalue.iloc[0]) for m in residual]).to_csv(out/'residual_ljung_box.csv',index=False)
    print(r.round(4).to_string(index=False))


# Optional exploratory extensions; not results from the original manuscript.
def extended_experiment(d, out, seeds=10):
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    import time
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    a=d[['EnergyUsage','EnergyCost','Rate']].to_numpy(); rows=[]
    # Genuine SSA: trajectory matrix, SVD, rank truncation, diagonal averaging.
    def ssa_last(x,w,rank=2):
        w=min(w,len(x)//2)
        if w<2: return x[-1]
        H=np.lib.stride_tricks.sliding_window_view(x,w).T
        U,S,V=np.linalg.svd(H,full_matrices=False)
        k=min(rank,len(S)); R=(U[:,:k]*S[:k])@V[:k]
        return R[-1,-1] # final anti-diagonal contains exactly one entry
    def causal_ssa(z,w):
        return np.array([[ssa_last(z[:i+1,j],w) for j in range(z.shape[1])] for i in range(len(z))])
    def prep(z,kind):
        if kind=='raw': return z
        if kind=='CMWS': return smooth(z)
        if kind.startswith('MA'): return pd.DataFrame(z).rolling(int(kind[2:]),min_periods=1).mean().to_numpy()
        if kind=='SSA': return causal_ssa(z,5)
        # Proposed adaptive SSA variant: choose window at each prefix using only
        # historical one-step persistence errors of reconstructed endpoints.
        candidates={w:causal_ssa(z,w) for w in (3,5,7)}
        result=z.copy()
        for i in range(6,len(z)):
            start=max(1,i-6)
            w=min(candidates,key=lambda w:np.mean((candidates[w][start-1:i-1,0]-z[start:i,0])**2))
            result[i]=candidates[w][i]
        return result
    class ExtendedModel(nn.Module):
        def __init__(self,h,att,gru=False):
            super().__init__(); self.rnn=(nn.GRU if gru else nn.LSTM)(3,h,2,batch_first=True,dropout=.2)
            self.attn=nn.Linear(h,1) if att else None; self.drop=nn.Dropout(.2); self.fc=nn.Linear(h,3)
        def forward(self,x):
            h,_=self.rnn(x); c=h[:,-1] if self.attn is None else (h*torch.softmax(self.attn(h),dim=1)).sum(1)
            return self.fc(self.drop(c))
    configs=[(f'{k}-'+('Attention-' if att else '')+'LSTM',k,48,att,False) for k in ('MA3','MA5','MA7','SSA','AdaptiveSSA') for att in (False,True)]
    configs += [(f'CMWS-Attention-LSTM-H{h}','CMWS',h,True,False) for h in (8,16,32)]
    configs += [('GRU','raw',48,False,True),('CMWS-Attention-GRU','CMWS',48,True,True)]
    for t in range(24,45):
        train=a[:t]; u=train[:,0]; sc=MinMaxScaler().fit(train); z=sc.transform(train); scale=np.abs(np.diff(u)).mean()
        def rec(name,seed,pred,seconds,params):
            rows.append(dict(model=name,seed=seed,month=str(d.Date.iloc[t]),actual=a[t,0],prediction=float(pred),naive_scale=scale,fit_seconds=seconds,parameters=params))
        for name,make in [('ARIMA(1,1,1)',lambda:ARIMA(u,order=(1,1,1)).fit()),('Damped-Holt',lambda:ExponentialSmoothing(u,trend='add',damped_trend=True,initialization_method='estimated').fit())]:
            start=time.perf_counter(); m=make(); rec(name,-1,np.asarray(m.forecast(1))[0],time.perf_counter()-start,0)
        cache={k:prep(z,k) for k in set(c[1] for c in configs)}
        for name,k,h,att,gru in configs:
            X,Y=sequences(cache[k],z,6); X=torch.tensor(X,dtype=torch.float32); Y=torch.tensor(Y,dtype=torch.float32); last=torch.tensor(cache[k][-6:][None],dtype=torch.float32)
            for seed in range(seeds):
                torch.manual_seed(seed); np.random.seed(seed); start=time.perf_counter()
                m=ExtendedModel(h,att,gru); opt=torch.optim.Adam(m.parameters(),lr=.001,weight_decay=1e-5)
                m.train()
                for _ in range(400):
                    opt.zero_grad(); loss=nn.functional.mse_loss(m(X),Y); loss.backward(); opt.step()
                m.eval()
                with torch.no_grad(): pred=sc.inverse_transform(m(last).numpy())[0,0]
                rec(name,seed,pred,time.perf_counter()-start,sum(p.numel() for p in m.parameters()))
        print(f'Extended origin {t-23}/21 completed',flush=True)
        pd.DataFrame(rows).to_csv(out/'extended_partial_forecasts.csv',index=False)
    f=pd.DataFrame(rows); f.to_csv(out/'extended_forecasts.csv',index=False)
    metrics=[]
    for (name,seed),g in f.groupby(['model','seed']):
        e=g.prediction-g.actual; ae=e.abs(); metrics.append(dict(model=name,seed=seed,MAE=ae.mean(),RMSE=np.sqrt((e**2).mean()),MAPE=(100*ae/g.actual).mean(),sMAPE=(200*ae/(g.actual.abs()+g.prediction.abs())).mean(),MASE=(ae/g.naive_scale.replace(0,np.nan)).mean(),Bias=e.mean(),MedianAE=ae.median()))
    pd.DataFrame(metrics).to_csv(out/'extended_seed_metrics.csv',index=False)
    pd.DataFrame(metrics).drop(columns='seed').groupby('model').agg(['mean','std']).to_csv(out/'extended_summary.csv')
    return f


def main(csv_path, output_dir="energies_final_results", existing_forecasts=None, extended=False):
    """Run forecasting and statistical validation together, or analyze saved forecasts."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    load(csv_path)  # Validate original monthly data in either mode.
    if existing_forecasts is None:
        forecast_experiment(csv_path, out)
        forecasts = out / "rolling_forecasts.csv"
    else:
        forecasts = Path(existing_forecasts)
    statistical_analysis(csv_path, forecasts, out / "statistics")
    if extended:
        extra=extended_experiment(load(csv_path),out / "extended")
        combined=pd.concat([pd.read_csv(forecasts),extra],ignore_index=True)
        combined.to_csv(out / "combined_forecasts.csv",index=False)
        statistical_analysis(csv_path,out / "combined_forecasts.csv",out / "extended_statistics")
    return out


def colab_main():
    import shutil
    from google.colab import files
    uploaded = files.upload()
    names = [name for name in uploaded if name.lower().endswith(".csv")]
    if len(names) != 1:
        raise ValueError("Upload exactly one original dataset CSV (data1_clean.csv).")
    out = main(names[0], extended=RUN_EXTENDED)
    archive = shutil.make_archive(str(out), "zip", root_dir=out)
    files.download(archive)


RUN_EXTENDED = False  # Set True for additional exploratory benchmarks.

if __name__ == "__main__":
    import sys
    if "google.colab" in sys.modules and "ipykernel" in sys.modules:
        colab_main()
    else:
        parser = argparse.ArgumentParser(description="Energies forecasting and statistical validation")
        parser.add_argument("csv", help="Original monthly electricity CSV")
        parser.add_argument("--out", default="energies_final_results")
        parser.add_argument("--existing-forecasts", help="Skip training and analyze an existing rolling_forecasts.csv")
        parser.add_argument("--extended", action="store_true", help="Run additional exploratory benchmarks")
        args = parser.parse_args()
        main(args.csv, args.out, args.existing_forecasts, args.extended)
