#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ═══════════════════════════════════════════════════════════════
#  BLOCO 21 — o que o parecer exige e ainda não existe
#
#  A. Composição do pareamento: falantes, sessões, gravações e pares
#     antes e depois da restrição, por classe, sexo e faixa etária.
#     Reconcilia os dois denominadores (os "5% dos pares" e o "um
#     terço das gravações"), que o parecer apontou como ambíguos.
#  B. Linhas de base demográficas alternativas: idade; idade+sexo;
#     idade em spline; idade×sexo. Seleção sempre dentro das dobras.
#  C. Sensibilidade sem os 8 falantes que aparecem sob os dois rótulos.
#  D. Sensibilidade por diagnóstico, para os grupos com n >= 10.
#
#  Não refaz extração de áudio. Precisa de a2_index.pkl,
#  svd_information.csv e, para D, de a2_oof_estratos.npz.
#  Roda em menos de dois minutos.
# ═══════════════════════════════════════════════════════════════
import os, sys, json, glob, time, html as _html, numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.model_selection import StratifiedGroupKFold

MIN_N, B_BOOT, SEEDS, FOLDS = 10, 2000, 5, 5
FAIXAS = [(0, 25), (25, 35), (35, 45), (45, 55), (55, 65), (65, 200)]
ROTULOS = ['<25', '25-34', '35-44', '45-54', '55-64', '65+']
TTY = sys.stdout.isatty()


def acha_todos(nome):
    c, vistos, achados = [], set(), []
    if len(sys.argv) > 1:
        c.append(sys.argv[1])
    c += [os.getcwd(), os.path.join(os.getcwd(), 'svd_cache'),
          os.path.join(os.getcwd(), 'artigo2'),
          os.path.join(os.getcwd(), 'artigo2', 'svd_cache')]
    for d in c:
        p = os.path.join(d, nome)
        if os.path.exists(p):
            r = os.path.realpath(p)
            if r not in vistos:
                vistos.add(r); achados.append(p)
    for raiz, _, arqs in os.walk(os.path.expanduser('~')):
        if nome in arqs:
            p = os.path.join(raiz, nome); r = os.path.realpath(p)
            if r not in vistos:
                vistos.add(r); achados.append(p)
    return achados


def so_digitos(v):
    d = ''.join(ch for ch in str(v) if ch.isdigit())
    return int(d) if d else -1


# ───────────────────────────── carga e verificação da junção ────────────────
cands_idx = acha_todos('a2_index.pkl')
if not cands_idx:
    print('Não achei a2_index.pkl. Passe a pasta:\n'
          '    python %s C:\\caminho' % os.path.basename(sys.argv[0])); sys.exit(1)
p_meta = acha_todos('svd_information.csv')
if not p_meta:
    print('Não achei svd_information.csv.'); sys.exit(1)
p_meta = p_meta[0]
META = pd.read_csv(p_meta, index_col=0).dropna(subset=['talkerage']).copy()
META['talkerage'] = META.talkerage.astype(float)
META['pathologies'] = META.pathologies.fillna('').astype(str)
_npat = int((META.sessiontype == 'p').sum())

melhor_idx, melhor_perfil = None, None
for p in cands_idx:
    try:
        d = pd.read_pickle(p)
    except Exception:
        continue
    if 'task' not in d.columns or 'label' not in d.columns:
        continue
    pt = d.task.value_counts()
    if len(pt) < 2 or pt.nunique() != 1:
        continue
    cob = float(d.label.sum()) / max(len(pt), 1) / max(_npat, 1)
    if cob < 0.95:
        melhor_idx, melhor_perfil = p, (len(d), dict(pt), cob)
        if glob.glob(os.path.join(os.path.dirname(p), 'emb_*_L4.npy')):
            break
if melhor_idx is None:
    print('PARE. Nenhum a2_index.pkl encontrado é o do subcorpus pareado.')
    sys.exit(1)

DIR = os.path.dirname(melhor_idx)
SAIDA = os.path.join(DIR, 'artigo2_saida'); os.makedirs(SAIDA, exist_ok=True)
idx = pd.read_pickle(melhor_idx)
print('índice   : %s' % melhor_idx)
print('metadados: %s' % p_meta)

mm = META.set_index('sessionid')
ses = set(META.sessionid.astype(int))
tipo_p = (mm.sessiontype == 'p')
cands = {}
if 'speaker_id' in idx.columns:
    cands['speaker_id'] = np.array([so_digitos(v) for v in idx.speaker_id.values])
if 'wav' in idx.columns:
    base = [os.path.basename(str(w)) for w in idx.wav.values]
    cands['wav'] = np.array([so_digitos(b.split('-')[0]) for b in base])
melhor, conc = None, -1.0
for nome, v in cands.items():
    dentro = np.isin(v, list(ses))
    if not dentro.any():
        continue
    esperado = tipo_p.reindex(v).values
    c = float(np.mean(esperado[dentro] == (idx.label.values[dentro] == 1)))
    print('chave %-12s concordância com o rótulo: %.2f%%' % (nome, 100 * c))
    if c > conc:
        melhor, conc = v, c
if conc < 0.999:
    print('PARE. Nenhuma coluna serve como identificador de sessão (melhor: %.1f%%).'
          % (100 * conc)); sys.exit(1)

idx = idx.copy(); idx['sessionid'] = melhor
for c in ('talkerid', 'talkersex', 'talkerage'):
    idx[c] = mm[c].reindex(idx.sessionid).values
idx['pathologies'] = mm['pathologies'].reindex(idx.sessionid).fillna('').values
idx['faixa'] = pd.cut(idx.talkerage, bins=[f[0] for f in FAIXAS] + [200],
                      labels=ROTULOS, right=False)
idx['estrato'] = idx.talkersex.astype(str) + ' ' + idx.faixa.astype(str)

# ═══════════════════════ A. composição do pareamento ════════════════════════
print('\n' + '─' * 64)
print('A. COMPOSIÇÃO — denominadores que o parecer exige')
print('─' * 64)

linhas_comp = []
for tarefa in sorted(idx.task.unique()):
    T = idx[idx.task == tarefa]
    for nome, sel in (('todas', T),):
        for cls, lab in (('saudável', 0), ('patológica', 1)):
            S = sel[sel.label == lab]
            linhas_comp.append({
                'tarefa': tarefa, 'conjunto': nome, 'classe': cls,
                'gravações': len(S), 'sessões': S.sessionid.nunique(),
                'falantes': S.talkerid.nunique(),
                'mulheres': int((S.talkersex == 'w').sum()),
                'homens': int((S.talkersex == 'm').sum()),
                'idade_média': round(float(S.talkerage.mean()), 2)})
COMP = pd.DataFrame(linhas_comp)
print(COMP.to_string(index=False))

# estratos com as duas classes presentes = suporte comum
T0 = idx[idx.task == sorted(idx.task.unique())[0]]
tab = []
n_par_tot = n_par_sup = 0
grav_sup = 0
for e, g in T0.groupby('estrato', observed=True):
    np_, nn = int((g.label == 1).sum()), int((g.label == 0).sum())
    pares = np_ * nn
    tab.append({'estrato': e, 'saudáveis': nn, 'patológicas': np_,
                'pares_no_estrato': pares,
                'falantes': g.talkerid.nunique()})
    n_par_sup += pares
    if np_ and nn:
        grav_sup += len(g)
n_par_tot = int((T0.label == 1).sum()) * int((T0.label == 0).sum())
EST = pd.DataFrame(tab).sort_values('pares_no_estrato', ascending=False)
print('\nestratos (sexo × faixa etária), tarefa %s:' % sorted(idx.task.unique())[0])
print(EST.to_string(index=False))
print('\nRECONCILIAÇÃO DOS DOIS DENOMINADORES')
print('  pares possíveis sem restrição   : %d' % n_par_tot)
print('  pares dentro do mesmo estrato   : %d  (%.1f%% dos pares)'
      % (n_par_sup, 100 * n_par_sup / max(n_par_tot, 1)))
print('  gravações em estratos com as duas classes: %d de %d  (%.1f%%)'
      % (grav_sup, len(T0), 100 * grav_sup / max(len(T0), 1)))
print('  -> o "5%%" é razão de PARES; o "um terço" é razão de GRAVAÇÕES.')
print('     São denominadores diferentes e ambos devem constar do texto.')
print('\n  faixas etárias (fixadas antes de olhar resultados): %s'
      % ', '.join('%s=[%d,%d)' % (r, a, b) for r, (a, b) in zip(ROTULOS, FAIXAS)))
print('  pareamento: sem reposição não se aplica — a AUC estratificada conta')
print('  TODOS os pares saudável×patológica dentro de cada estrato, sem sortear.')

# ═══════════════════ B. linhas de base demográficas alternativas ════════════
print('\n' + '─' * 64)
print('B. LINHAS DE BASE DEMOGRÁFICAS — o baseline é uma especificação')
print('─' * 64)


def rk(v):
    return rankdata(v) / len(v)


def auc(s, y):
    ip, ineg = np.where(y == 1)[0], np.where(y == 0)[0]
    if not len(ip) or not len(ineg):
        return float('nan')
    r = rankdata(np.concatenate([s[ip], s[ineg]]))
    return (r[:len(ip)].sum() - len(ip) * (len(ip) + 1) / 2.0) / (len(ip) * len(ineg))


def desenha(X, y, g, nome):
    """OOF agrupada por falante, 5 seeds × 5 folds, nada ajustado fora da dobra."""
    O = []
    for seed in range(SEEDS):
        oof = np.zeros(len(y))
        cv = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=seed)
        for tr, te in cv.split(X, y, groups=g):
            sc = StandardScaler().fit(X[tr])
            m = LogisticRegression(max_iter=3000, C=1.0, class_weight='balanced')
            m.fit(sc.transform(X[tr]), y[tr])
            oof[te] = m.predict_proba(sc.transform(X[te]))[:, 1]
        O.append(oof)
    s = np.mean([rk(o) for o in O], axis=0)
    return s, auc(s, y)


def boot(s, y, g, B=B_BOOT, seed=0):
    rng = np.random.default_rng(seed)
    fal = np.unique(g)
    por = {f: np.where(g == f)[0] for f in fal}
    out = []
    for _ in range(B):
        esc = rng.choice(fal, len(fal), replace=True)
        ii = np.concatenate([por[f] for f in esc])
        a = auc(s[ii], y[ii])
        if a == a:
            out.append(a)
    return np.percentile(out, [2.5, 97.5])


base_res = []
for tarefa in sorted(idx.task.unique()):
    T = idx[idx.task == tarefa].reset_index(drop=True)
    y = T.label.values.astype(int)
    g = T.talkerid.values
    idade = T.talkerage.values.reshape(-1, 1)
    sexo = (T.talkersex == 'w').values.astype(float).reshape(-1, 1)
    spl = SplineTransformer(n_knots=5, degree=3,
                            include_bias=False).fit_transform(idade)
    especs = {
        'idade': idade,
        'idade + sexo': np.hstack([idade, sexo]),
        'idade (spline)': spl,
        'idade (spline) + sexo': np.hstack([spl, sexo]),
        'idade × sexo': np.hstack([idade, sexo, idade * sexo]),
        'idade (spline) × sexo': np.hstack([spl, sexo, spl * sexo]),
    }
    for nome, X in especs.items():
        s, a = desenha(np.asarray(X, float), y, g, nome)
        lo, hi = boot(s, y, g)
        base_res.append({'tarefa': tarefa, 'especificação': nome,
                         'AUC': round(a, 4), 'ic_baixo': round(lo, 4),
                         'ic_alto': round(hi, 4)})
        print('  %-8s %-24s AUC %.4f [%.4f, %.4f]'
              % (tarefa, nome, a, lo, hi))
BASE = pd.DataFrame(base_res)
melhor_base = BASE.loc[BASE.groupby('tarefa').AUC.idxmax()]
print('\n  melhor especificação por tarefa:')
print(melhor_base.to_string(index=False))
print('  Se alguma superar idade+sexo, o texto deve citar ESTA como linha de')
print('  base, porque um comparador mais forte torna o resultado negativo mais')
print('  difícil de contestar, não menos.')

# ═════════════ C. sensibilidade sem os falantes de rótulo misto ═════════════
print('\n' + '─' * 64)
print('C. FALANTES COM OS DOIS RÓTULOS')
print('─' * 64)
mistos = (idx.groupby('talkerid').label.nunique() > 1)
mistos = set(mistos[mistos].index)
print('  falantes que aparecem como saudável E patológico: %d' % len(mistos))
print('  gravações envolvidas: %d de %d' % (int(idx.talkerid.isin(mistos).sum()),
                                            len(idx)))
sens_res = []
for tarefa in sorted(idx.task.unique()):
    T = idx[(idx.task == tarefa) & (~idx.talkerid.isin(mistos))].reset_index(drop=True)
    y = T.label.values.astype(int); g = T.talkerid.values
    X = np.hstack([T.talkerage.values.reshape(-1, 1),
                   (T.talkersex == 'w').values.astype(float).reshape(-1, 1)])
    s, a = desenha(X, y, g, 'idade+sexo sem mistos')
    lo, hi = boot(s, y, g)
    sens_res.append({'tarefa': tarefa, 'AUC_sem_mistos': round(a, 4),
                     'ic_baixo': round(lo, 4), 'ic_alto': round(hi, 4),
                     'n': len(T)})
    print('  %-8s idade+sexo sem mistos: AUC %.4f [%.4f, %.4f]  (n=%d)'
          % (tarefa, a, lo, hi, len(T)))
SENS = pd.DataFrame(sens_res)

# ═══════════════════ D. sensibilidade por diagnóstico ═══════════════════════
print('\n' + '─' * 64)
print('D. POR DIAGNÓSTICO — usa os escores OOF já salvos, não reajusta nada')
print('─' * 64)
npz = [p for p in acha_todos('a2_oof_estratos.npz')]
DIAG = pd.DataFrame()
if not npz:
    print('  a2_oof_estratos.npz não encontrado; parte D pulada.')
    print('  (o resto do bloco está completo e os CSV já foram gravados)')
else:
    Z = np.load(npz[0], allow_pickle=True)
    print('  npz: %s' % npz[0])
    print('  chaves: %s' % ', '.join(list(Z.keys())[:12]))
    # A tarefa já está na CHAVE do escore (egemaps|vogal, hubert|frase...), então
    # não se itera sobre idx.task: isso duplicaria cada linha. E arrays de
    # bookkeeping do npz (rótulo, identificador de falante) têm o comprimento
    # certo mas não são escores — entram como AUC 1.00 e 0.97 se não forem
    # excluídos, o que polui a tabela inteira.
    T = idx[idx.task == sorted(idx.task.unique())[0]].reset_index(drop=True)
    sa = T.label.values == 0
    yv = T.label.values.astype(int)
    idade_grupo = T[T.label == 1].groupby('pathologies').talkerage.mean()
    sess_grupo = T[T.label == 1].groupby('pathologies').sessionid.nunique()
    linhas = []
    for chave in Z.keys():
        if str(chave).split('|')[0] in ('y', 'g', 'labels', 'groups', 'talker'):
            continue
        try:
            v = np.asarray(Z[chave], float).ravel()
        except Exception:
            continue
        if v.shape[0] != len(T):
            continue
        # um vetor que reproduz o rótulo ou o falante não é um escore
        a_tot = auc(v, yv)
        if a_tot > 0.995 or len(np.unique(v)) < 10:
            print('  ignorado (não é escore): %s  AUC_total=%.3f' % (chave, a_tot))
            continue
        for diag, gg in T[T.label == 1].groupby('pathologies'):
            if gg.sessionid.nunique() < MIN_N:
                continue
            sel = np.zeros(len(T), bool); sel[gg.index.values] = True
            m = sel | sa
            linhas.append({'escore': chave, 'diagnóstico': diag,
                           'gravações': len(gg),
                           'sessões': int(sess_grupo.get(diag, 0)),
                           'idade_média': round(float(idade_grupo.get(diag, np.nan)), 2),
                           'AUC_vs_saudáveis': round(auc(v[m], yv[m]), 4)})
    DIAG = pd.DataFrame(linhas)
    if len(DIAG):
        print(DIAG.pivot_table(index=['diagnóstico', 'idade_média', 'sessões'],
                               columns='escore',
                               values='AUC_vs_saudáveis').to_string())
        print('\n  os grupos mais velhos são mais fáceis de detectar?')
        from scipy.stats import spearmanr as _sp
        for esc, g_ in DIAG.groupby('escore'):
            if g_['idade_média'].notna().sum() < 4:
                continue
            rho, _p = _sp(g_['idade_média'], g_['AUC_vs_saudáveis'])
            print('    %-20s ρ = %+.3f  (%d grupos)' % (esc, rho, len(g_)))
        print('    Com poucos grupos nenhum p vale; o que conta é o SINAL ser')
        print('    o mesmo em representações independentes. E idade e gravidade')
        print('    do diagnóstico estão confundidas: o grupo mais velho também')
        print('    é o de lesão mais severa.')
    else:
        print('  nenhum vetor do npz tem o comprimento do índice; parte D vazia.')

# ───────────────────────────────── saída ────────────────────────────────────
COMP.to_csv(os.path.join(SAIDA, 'S3_composicao.csv'), index=False)
EST.to_csv(os.path.join(SAIDA, 'S3_estratos.csv'), index=False)
BASE.to_csv(os.path.join(SAIDA, 'S4_baselines_demograficos.csv'), index=False)
SENS.to_csv(os.path.join(SAIDA, 'S5_sem_rotulo_misto.csv'), index=False)
if len(DIAG):
    DIAG.to_csv(os.path.join(SAIDA, 'S6_por_diagnostico.csv'), index=False)

resumo = {'pares_sem_restricao': int(n_par_tot),
          'pares_no_mesmo_estrato': int(n_par_sup),
          'fracao_pares': round(n_par_sup / max(n_par_tot, 1), 4),
          'gravacoes_em_estratos_com_as_duas_classes': int(grav_sup),
          'fracao_gravacoes': round(grav_sup / max(len(T0), 1), 4),
          'falantes_rotulo_misto': len(mistos),
          'faixas': ROTULOS}
json.dump(resumo, open(os.path.join(SAIDA, 'S3_resumo.json'), 'w'), indent=1)

# ── relatório HTML, identidade escura + laranja ─────────────────────────────
CSS = """
body{background:#121212;color:#e8e6e3;font:14px/1.6 -apple-system,Segoe UI,
Roboto,sans-serif;margin:0;padding:34px 28px;}
h1{color:#ff8c42;font-size:21px;margin:0 0 4px;}
h2{color:#ff8c42;font-size:15px;margin:30px 0 10px;border-bottom:1px solid #2e2e2e;
padding-bottom:6px;}
.sub{color:#9a9a9a;font-size:12px;margin-bottom:22px;}
table{border-collapse:collapse;width:100%;margin:10px 0 4px;font-size:12.5px;}
th{background:#1d1d1d;color:#ff8c42;text-align:left;padding:7px 9px;
border-bottom:1px solid #333;font-weight:600;}
td{padding:6px 9px;border-bottom:1px solid #222;}
tr:hover td{background:#191919;}
.nota{color:#9a9a9a;font-size:12px;margin:8px 0 0;}
.cx{background:#1a1a1a;border-left:3px solid #ff8c42;padding:12px 15px;
margin:14px 0;border-radius:0 4px 4px 0;}
code{color:#ffb380;}
"""


def esc(s):
    return _html.escape(str(s))


def htab(df, n=200):
    if df is None or not len(df):
        return '<p class="nota">(vazio)</p>'
    d = df.head(n)
    h = '<tr>' + ''.join('<th>%s</th>' % esc(c) for c in d.columns) + '</tr>'
    r = ''.join('<tr>' + ''.join('<td>%s</td>' % esc(v) for v in row) + '</tr>'
                for row in d.values)
    return '<table>%s%s</table>' % (h, r)


H = ['<!doctype html><html lang="pt-BR"><head><meta charset="utf-8">',
     '<title>Bloco 21</title><style>%s</style></head><body>' % CSS,
     '<h1>Bloco 21 — respostas ao parecer</h1>',
     '<div class="sub">%s · índice: %s</div>'
     % (time.strftime('%d/%m/%Y %H:%M'), esc(melhor_idx)),
     '<h2>A. Composição por tarefa e classe</h2>', htab(COMP),
     '<div class="cx"><b>Reconciliação dos denominadores.</b> '
     'Pares possíveis sem restrição: <code>%d</code>. Pares dentro do mesmo '
     'estrato de sexo e faixa etária: <code>%d</code> (<code>%.1f%%</code>). '
     'Gravações em estratos que contêm as duas classes: <code>%d</code> de '
     '<code>%d</code> (<code>%.1f%%</code>). Os dois números do texto medem '
     'coisas diferentes e ambos precisam aparecer com seu denominador.</div>'
     % (n_par_tot, n_par_sup, 100 * n_par_sup / max(n_par_tot, 1),
        grav_sup, len(T0), 100 * grav_sup / max(len(T0), 1)),
     '<h2>Estratos</h2>', htab(EST),
     '<p class="nota">Faixas fixadas antes da inspeção dos resultados: %s. '
     'A AUC estratificada conta todos os pares saudável×patológica dentro de '
     'cada estrato; não há sorteio nem reposição.</p>'
     % esc(', '.join(ROTULOS)),
     '<h2>B. Linhas de base demográficas alternativas</h2>', htab(BASE),
     '<div class="cx">Se uma especificação flexível superar idade+sexo, ela '
     'passa a ser a linha de base do artigo. Um comparador mais forte torna o '
     'resultado negativo <b>mais</b> difícil de contestar.</div>',
     '<h2>C. Falantes com os dois rótulos</h2>',
     '<p class="nota">%d falantes, %d gravações.</p>'
     % (len(mistos), int(idx.talkerid.isin(mistos).sum())), htab(SENS),
     '<h2>D. Por diagnóstico</h2>', htab(DIAG, 300),
     '</body></html>']
rel = os.path.join(SAIDA, 'relatorio_bloco21.html')
open(rel, 'w', encoding='utf-8').write('\n'.join(H))
_t = idx.drop_duplicates('sessionid')
_y = _t.label.values.astype(int)
print('\nVAZAMENTO POTENCIAL PELO IDENTIFICADOR')
print('  talkerid sozinho separa as classes com AUC %.4f'
      % auc(_t.talkerid.astype(float).values, _y))
print('  sessionid sozinho, AUC %.4f'
      % auc(_t.sessionid.astype(float).values, _y))
print('  Se o primeiro for alto, os identificadores foram atribuídos em blocos')
print('  por classe, e qualquer modelo que recupere identidade de falante ganha')
print('  o rótulo quase de graça. É o argumento mais direto para agrupar as')
print('  dobras por falante.')
print('\nrelatório: %s' % rel)
print('CSVs    : S3_composicao, S3_estratos, S4_baselines_demograficos,')
print('          S5_sem_rotulo_misto%s' % (', S6_por_diagnostico' if len(DIAG) else ''))
print('✅ Bloco 21 completo')
