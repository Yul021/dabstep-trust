import json, sys, pandas as pd, numpy as np
C=sys.argv[1]+'/data/context/'
P=pd.read_csv(C+'payments.csv'); F=json.load(open(C+'fees.json')); M=json.load(open(C+'merchant_data.json'))
P['month']=pd.to_datetime(P.year*1000+P.day_of_year,format='%Y%j').dt.month
def num(s):
    s=s.replace('%','');m={'k':1e3,'m':1e6}
    return float(s[:-1])*m[s[-1]] if s[-1] in m else float(s)
def inr(r,x):
    if r is None: return True
    if r[0]=='<': return x<num(r[1:])
    if r[0]=='>': return x>num(r[1:])
    a,b=r.split('-'); return num(a)<=x<=num(b)
def cap(r,d):
    if r is None or r==d: return True
    if d in('immediate','manual'): return False
    d=int(d); return (r=='<3' and d<3) or (r=='3-5' and 3<=d<=5) or (r=='>5' and d>5)
def match(m,scheme,credit,aci,intra,vol=None,fr=None,nullonly=False):
    out=[]
    for f in F:
        if f['card_scheme']!=scheme: continue
        if f['account_type'] and m['account_type'] not in f['account_type']: continue
        if f['merchant_category_code'] and m['merchant_category_code'] not in f['merchant_category_code']: continue
        if not cap(f['capture_delay'],m['capture_delay']): continue
        if f['is_credit'] is not None and f['is_credit']!=credit: continue
        if f['aci'] and aci not in f['aci']: continue
        if intra is not None and f['intracountry'] is not None and bool(f['intracountry'])!=intra: continue
        if nullonly:
            if f['monthly_volume'] is not None or f['monthly_fraud_level'] is not None: continue
        elif vol is not None:
            if not inr(f['monthly_volume'],vol) or not inr(f['monthly_fraud_level'],fr): continue
        out.append(f)
    return out
fee=lambda f,a:f['fixed_amount']+f['rate']*a/10000
def month(i,mo):
    d=P[(P.merchant==M[i]['merchant'])&(P.month==mo)]
    v=d.eur_amount.sum(); fr=100*d[d.has_fraudulent_dispute].eur_amount.sum()/v
    return M[i],d,v,fr
POL={'first':lambda l,a:fee(l[0],a),'last':lambda l,a:fee(l[-1],a),'mean':lambda l,a:np.mean([fee(f,a) for f in l]),'min':lambda l,a:min(fee(f,a) for f in l)}
def txfees(i,mo,nullonly=False):
    m,d,v,fr=month(i,mo); res=[]
    for r in d.itertuples():
        res.append((r,match(m,r.card_scheme,r.is_credit,r.aci,r.issuing_country==r.acquirer_country,v,fr,nullonly)))
    return res
def summary(i,mo):
    t=txfees(i,mo); hit=[(r,l) for r,l in t if l]
    print(f'  merchant {i} month {mo}: n={len(t)} matched={len(hit)} multi={sum(len(l)>1 for r,l in hit)} vol={month(i,mo)[2]:.0f} fraud={month(i,mo)[3]:.2f}')
    for k,p in POL.items():
        x=[p(l,r.eur_amount) for r,l in hit]; print(f'    {k}: total={sum(x):.4f} avg={np.mean(x):.4f}')
