#!/usr/bin/env python3
# ═══════════════════════════════════════════════════════════════
# ARTIGO 2 — BLOCO 20
# A tabela do modelo incremental, com um estimador só
#
# A tabela que o Bloco 18 imprimiu mistura dois estimadores na
# coluna de AUC: as linhas herdadas do Bloco 16 saem como AUC
# agrupada fora da dobra, as calculadas ali saem como média das
# dobras. A diferença entre os dois é de uns 0,01 e NÃO afeta
# nenhum contraste — todos saem dos mesmos escores agrupados —, mas
# numa tabela de artigo isso é indefensável.
#
# Este bloco refaz a tabela com AUC agrupada em todas as linhas, que
# é a quantidade sobre a qual o bootstrap opera, e exporta em CSV.
#
# Não ajusta nenhum modelo pesado: lê os escores que o Bloco 18
# gravou e só refaz as três linhas de base demográficas, que são
# regressões de duas colunas. Roda em segundos.
#
#     python artigo2_bloco20_tabela.py
#     python artigo2_bloco20_tabela.py C:\caminho\da\pasta
# ═══════════════════════════════════════════════════════════════
import os, sys, json, time, html as _html, numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

NF, B = 5, 2000
SEEDS = [42, 7, 101, 2024, 31337]
LR = dict(max_iter=3000, C=1.0, class_weight='balanced')
MODELOS = ['hubert', 'wav2vec2pt', 'wavlm']
ROTULO = {'hubert': 'HuBERT', 'wav2vec2pt': 'wav2vec 2.0', 'wavlm': 'WavLM'}
TAREFAS = ('vogal', 'frase')

def acha(nome, extra=()):
    c = list(extra)
    if len(sys.argv) > 1: c += [sys.argv[1], os.path.join(sys.argv[1], 'artigo2_saida')]
    c += [os.getcwd(), os.path.join(os.getcwd(), 'artigo2_saida'),
          os.path.join(os.getcwd(), 'svd_cache'),
          os.path.join(os.getcwd(), 'svd_cache', 'artigo2_saida')]
    for d in c:
        p = os.path.join(d, nome)
        if os.path.exists(p): return p
    for raiz, _, arqs in os.walk(os.path.expanduser('~')):
        if nome in arqs: return os.path.join(raiz, nome)
    return None

p_oof = acha('a2_oof_fusao.npz')
if p_oof is None:
    print('Não achei a2_oof_fusao.npz. Rode o Bloco 18 primeiro, ou passe a pasta.'); sys.exit(1)
SAIDA = os.path.dirname(p_oof)
p_idx = acha('a2_index.pkl', extra=(os.path.dirname(SAIDA),))
p_meta = acha('svd_information.csv', extra=(os.path.dirname(SAIDA), SAIDA))
if p_idx is None or p_meta is None:
    print('Preciso de a2_index.pkl e svd_information.csv para as linhas demográficas.'); sys.exit(1)
print('escores  : %s' % p_oof)

z = np.load(p_oof, allow_pickle=True)
M = {tuple(f.split('|')): z[f] for f in z.files if f.split('|')[0] not in ('y','g','est','mask')}
Y = {tk: (z['y|%s' % tk], z['g|%s' % tk].astype(str)) for tk in TAREFAS}
EMBL = [t for t in MODELOS if ('0', t, 'vogal') in M]
print('modelos  : %s | %d gravações por tarefa' % (', '.join(ROTULO[t] for t in EMBL),
                                                   len(Y['vogal'][0])))

# demografia, rejuntada do zero (duas colunas, custo desprezível)
idx = pd.read_pickle(p_idx)
META = pd.read_csv(p_meta, index_col=0).dropna(subset=['talkerage'])
def dig(v):
    d = ''.join(ch for ch in str(v) if ch.isdigit()); return int(d) if d else -1
ses = set(META.sessionid.astype(int))
cands = [np.array([dig(v) for v in idx.speaker_id.values]),
         np.array([dig(os.path.basename(str(w)).split('-')[0]) for w in idx.wav.values])]
sid = max(cands, key=lambda v: np.isin(v, list(ses)).mean())
if np.isin(sid, list(ses)).mean() < 0.95:
    print('pareamento com os metadados abaixo de 95%; não dá para refazer as linhas demográficas.')
    sys.exit(1)
idx = idx.copy(); idx['sessionid'] = sid
mm = META.set_index('sessionid')
idx['talkerage'] = mm['talkerage'].reindex(idx.sessionid).values.astype(float)
idx['talkersex'] = mm['talkersex'].reindex(idx.sessionid).values
DEM = {'vogal': idx[idx.task == 'vowel'], 'frase': idx[idx.task == 'phrase']}
COV = {tk: np.c_[DEM[tk].talkerage.values.astype(float),
                 (DEM[tk].talkersex.values == 'w').astype(float)] for tk in TAREFAS}

def oof_simples(X, tk, seed=SEEDS[0]):
    y, g = Y[tk]
    o = np.zeros(len(y))
    cv = StratifiedGroupKFold(n_splits=NF, shuffle=True, random_state=seed)
    for tr, te in cv.split(X, y, g):
        sc = StandardScaler().fit(X[tr]); Z = sc.transform(X)
        o[te] = LogisticRegression(random_state=seed, **LR).fit(
            Z[tr], y[tr]).predict_proba(Z[te])[:, 1]
    return o

def boot(oa, ob, tk, B=B, seed=42):
    y, g = Y[tk]
    rng = np.random.default_rng(seed)
    spk = np.unique(g); ii = {s: np.where(g == s)[0] for s in spk}; d = []
    for _ in range(B):
        smp = rng.choice(spk, len(spk), replace=True)
        j = np.concatenate([ii[s] for s in smp])
        if y[j].min() == y[j].max(): continue
        d.append(roc_auc_score(y[j], oa[j]) - roc_auc_score(y[j], ob[j]))
    d = np.array(d); lo, hi = np.percentile(d, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)

print('refazendo as linhas demográficas...')
DEMO = {}
for tk in TAREFAS:
    DEMO[(tk, 'M0 age')] = oof_simples(COV[tk][:, :1], tk)
    DEMO[(tk, 'M1 sex')] = oof_simples(COV[tk][:, 1:], tk)
    DEMO[(tk, 'M2 age + sex')] = oof_simples(COV[tk], tk)

LINHAS = []
for tk in TAREFAS:
    base = DEMO[(tk, 'M2 age + sex')]
    for nome in ('M0 age', 'M1 sex', 'M2 age + sex'):
        o = DEMO[(tk, nome)]
        d = None if nome == 'M2 age + sex' else boot(o, base, tk)
        LINHAS.append((tk, nome, roc_auc_score(Y[tk][0], o), d))
    fila = ([('M3 eGeMAPS', ('0', 'egemaps', tk))]
            + [('M4 %s' % ROTULO[t], ('0', t, tk)) for t in EMBL]
            + [('M5 %s + eGeMAPS' % ROTULO[t], ('0', t + '_fus', tk)) for t in EMBL]
            + [('M6 eGeMAPS + age/sex', ('1', 'egemaps', tk))]
            + [('M7 %s + age/sex' % ROTULO[t], ('1', t, tk)) for t in EMBL]
            + [('M8 %s + eGeMAPS + age/sex' % ROTULO[t], ('1', t + '_fus', tk)) for t in EMBL])
    for nome, k in fila:
        if k not in M: continue
        LINHAS.append((tk, nome, roc_auc_score(Y[tk][0], M[k]), boot(M[k], base, tk)))
    print('  %s pronto' % tk)

_CSS_ = """
:root{color-scheme:dark}
body{background:#0c0d10;color:#e9ecef;margin:0;padding:28px 18px;
font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
.wrap{max-width:1000px;margin:0 auto}
h1{color:#ff7a1a;font-size:17px;letter-spacing:.06em;text-transform:uppercase;margin:0 0 4px}
.sub{color:#9aa3ad;font-size:12px;margin-bottom:22px;line-height:1.6}
.svdp{background:#14161a;border-left:4px solid #ff7a1a;border-radius:6px;padding:14px 18px;margin:12px 0}
.svdp h3{margin:0 0 12px;color:#ff7a1a;font-size:13px;letter-spacing:.08em;text-transform:uppercase}
table{border-collapse:collapse;width:100%}
th{text-align:right;color:#ff9d52;border-bottom:1px solid #3a3f47;padding:6px 10px;font-weight:600;font-size:13px}
th:first-child,td:first-child{text-align:left}
td{padding:5px 10px;border-bottom:1px solid #22262c;text-align:right;font-size:13px}
tr:last-child td{border-bottom:none}
.note{color:#9aa3ad;font-size:12px;margin-top:12px;line-height:1.55}
.sig{color:#7ddf8f}.nsig{color:#9aa3ad}.alert{color:#ff6b6b}.base{color:#ffd7b0;font-weight:700}
"""
def esc(s):
    s = str(s)
    return s if ('<b>' in s or '<span' in s) else _html.escape(s)
linhas_html = []
for tk, nome, auc, d in LINHAS:
    if d is None:
        linhas_html.append([tk, '<b>%s</b>' % nome, '<span class="base">%.3f</span>' % auc,
                            '<span class="base">referência</span>'])
    else:
        cor = 'sig' if d[1] * d[2] > 0 else 'nsig'
        if d[1] * d[2] > 0 and d[0] < 0: cor = 'alert'
        linhas_html.append([tk, nome, '%.3f' % auc,
                            '<span class="%s">%+.4f</span> [%+.4f, %+.4f]' % (cor, d[0], d[1], d[2])])
h = '<table><tr>' + ''.join('<th>%s</th>' % c for c in
    ['Tarefa', 'Modelo', 'AUC (agrupada, fora da dobra)', 'Δ vs idade + sexo (IC 95%)']) + '</tr>'
for r in linhas_html: h += '<tr>' + ''.join('<td>%s</td>' % esc(c) for c in r) + '</tr>'
h += '</table>'
HTML = ('<!doctype html><html lang="pt-BR"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<title>Artigo 2 · Bloco 20</title><style>' + _CSS_ + '</style></head><body><div class="wrap">'
        '<h1>Artigo 2 · modelo incremental, estimador único</h1>'
        '<div class="sub">%s · AUC agrupada fora da dobra em todas as linhas</div>'
        '<div class="svdp"><h3>Modelo incremental</h3>%s'
        '<div class="note">Toda a coluna de AUC é a mesma quantidade: a AUC calculada de uma vez '
        'sobre os escores fora da dobra promediados entre as %d sementes — a mesma sobre a qual o '
        'bootstrap opera. Vermelho marca intervalo que exclui zero <b>abaixo</b> da linha de base '
        'demográfica; verde, acima. Modelos M6 a M8 já recebem idade e sexo como colunas.</div>'
        '</div></div></body></html>' % (time.strftime('%d/%m/%Y %H:%M'), h, len(SEEDS)))
rel = os.path.join(SAIDA, 'relatorio_bloco20.html')
open(rel, 'w', encoding='utf-8').write(HTML)
pd.DataFrame([{'task': tk, 'model': n, 'auc_pooled': a,
               'delta_vs_demog': (d[0] if d else None),
               'ci_low': (d[1] if d else None), 'ci_high': (d[2] if d else None)}
              for tk, n, a, d in LINHAS]).to_csv(
    os.path.join(SAIDA, 'T14_incremental.csv'), index=False, float_format='%.4f')
print('─' * 64)
for tk in TAREFAS:
    sub = [(n, a, d) for t, n, a, d in LINHAS if t == tk and d is not None]
    acima = sum(1 for _, _, d in sub if d[0] > 0 and d[1] * d[2] > 0)
    abaixo = sum(1 for _, _, d in sub if d[0] < 0 and d[1] * d[2] > 0)
    print('%-6s acima da base: %d   abaixo: %d   de %d modelos' % (tk, acima, abaixo, len(sub)))
print('─' * 64)
print('relatório: %s' % rel)
print('CSV      : %s' % os.path.join(SAIDA, 'T14_incremental.csv'))
print('✅ Bloco 20 completo')
