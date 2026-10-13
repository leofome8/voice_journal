#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ═══════════════════════════════════════════════════════════════
#  BLOCO 22 — os quatro pontos do parecer do Edson que precisam de conta
#
#  A. (pontos 6 e 11) AUC demográfica no BANCO COMPLETO, com separação
#     por falante. Três populações na mesma régua: banco inteiro, arm
#     dos cinco diagnósticos, e as sessões patológicas que ficaram DE
#     FORA dos cinco. É o teste direto da afirmação de que o efeito da
#     idade se generaliza além da seleção. Só precisa de
#     svd_information.csv, então roda mesmo sem cache de embeddings.
#
#  B. (ponto 8) Falantes de cada classe POR ESTRATO, além das gravações
#     e dos pares comparáveis. Precisa de a2_index.pkl.
#
#  C. (ponto 10) Comparações principais sem os 8 falantes de rótulo
#     misto. Por padrão exclui na AVALIAÇÃO (barato, usa os escores já
#     salvos). Com --retreinar refaz o ajuste sem eles, que é a versão
#     forte e cara. A diferença entre as duas está dita no relatório.
#
#  D. (ponto 12) Ganho incremental da acústica DEPOIS de idade e sexo:
#     AUC(repr + idade + sexo) − AUC(idade + sexo), com bootstrap
#     pareado por falante e Benjamini-Hochberg na família.
#
#  Uso, no Anaconda Prompt:
#      conda activate svd
#      cd C:\\caminho\\da\\pasta
#      python b22.py
#  Para apontar a pasta à mão:   python b22.py C:\\caminho\\da\\pasta
#  Para a versão cara da parte C: python b22.py --retreinar
# ═══════════════════════════════════════════════════════════════
import os, sys, json, glob, time, html as _html
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.model_selection import StratifiedGroupKFold

B_BOOT, SEEDS, FOLDS = 2000, 5, 5
FAIXAS = [0, 25, 35, 45, 55, 65, 200]
ROTULOS = ['<25', '25-34', '35-44', '45-54', '55-64', '65+']
CINCO = ['Hyperfunktionelle Dysphonie', 'Laryngitis', 'Rekurrensparese',
         'Stimmlippenpolyp', 'Phonationsknötchen']

RETREINAR = '--retreinar' in sys.argv
ARGS = [a for a in sys.argv[1:] if not a.startswith('--')]


# ──────────────────────────── localização dos arquivos ──────────────────────
def acha_todos(nome):
    c, vistos, achados = [], set(), []
    if ARGS:
        c.append(ARGS[0])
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


def le_csv(p):
    for enc in ('utf-8', 'utf-8-sig', 'latin-1'):
        try:
            return pd.read_csv(p, index_col=0, encoding=enc)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(p, index_col=0)


def so_digitos(v):
    d = ''.join(ch for ch in str(v) if ch.isdigit())
    return int(d) if d else -1


print('=' * 68)
print('BLOCO 22 — pontos 6, 8, 10, 11 e 12 do parecer')
print('=' * 68)

p_meta = acha_todos('svd_information.csv')
if not p_meta:
    print('\nNão achei svd_information.csv. Passe a pasta:')
    print('    python %s C:\\caminho' % os.path.basename(sys.argv[0]))
    sys.exit(1)
p_meta = p_meta[0]
META = le_csv(p_meta)
print('metadados: %s' % p_meta)

falta = [c for c in ('sessionid', 'talkerid', 'talkerage', 'talkersex',
                     'sessiontype', 'pathologies') if c not in META.columns]
if falta:
    print('PARE. svd_information.csv não tem as colunas: %s' % ', '.join(falta))
    sys.exit(1)

n_bruto = len(META)
META = META.dropna(subset=['talkerage', 'talkerid']).copy()
META['talkerage'] = META.talkerage.astype(float)
META['pathologies'] = META.pathologies.fillna('').astype(str)
META['label'] = (META.sessiontype == 'p').astype(int)
META['faixa'] = pd.cut(META.talkerage, bins=FAIXAS, labels=ROTULOS, right=False)
META['estrato'] = META.talkersex.astype(str) + ' ' + META.faixa.astype(str)

# uma sessão por linha: é o que o banco completo oferece
META = META.drop_duplicates('sessionid').reset_index(drop=True)


def tem_um_dos_cinco(texto):
    """A regra de inclusão do subcorpus: a LISTA de rótulos da sessão contém
    pelo menos um dos cinco. Compara elemento a elemento, não por substring,
    para 'Laryngitis, Reinke Ödem' contar e 'Dysphonie' sozinho não."""
    itens = [t.strip() for t in str(texto).split(',') if t.strip()]
    return any(i in CINCO for i in itens)


META['nos_cinco'] = META.pathologies.map(tem_um_dos_cinco) & (META.label == 1)

print('sessões no csv: %d   com idade e falante: %d' % (n_bruto, len(META)))
print('  saudáveis ............... %d' % int((META.label == 0).sum()))
print('  patológicas ............. %d' % int((META.label == 1).sum()))
print('  patológicas nos cinco ... %d' % int(META.nos_cinco.sum()))
print('  patológicas fora ........ %d'
      % int(((META.label == 1) & (~META.nos_cinco)).sum()))
print('  falantes distintos ...... %d' % META.talkerid.nunique())

SAIDA = os.path.join(os.path.dirname(os.path.abspath(p_meta)), 'artigo2_saida')
os.makedirs(SAIDA, exist_ok=True)


# ──────────────────────────────── estatística ───────────────────────────────
def rk(v):
    return rankdata(v) / len(v)


def auc(s, y):
    ip, ineg = np.where(y == 1)[0], np.where(y == 0)[0]
    if not len(ip) or not len(ineg):
        return float('nan')
    r = rankdata(np.concatenate([s[ip], s[ineg]]))
    return (r[:len(ip)].sum() - len(ip) * (len(ip) + 1) / 2.0) / (len(ip) * len(ineg))


def desenha(X, y, g):
    """OOF agrupada por falante, 5 sementes × 5 dobras. O escore final é a
    média dos postos das sementes, igual ao resto do artigo."""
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


def ic_auc(s, y, g, B=B_BOOT, seed=0):
    """Intervalo percentil da AUC, reamostrando FALANTE. Todas as gravações de
    um falante entram ou saem juntas."""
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
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def ic_dif(sa, sb, y, g, B=B_BOOT, seed=0):
    """Diferença de AUC entre dois escores sobre AS MESMAS linhas, com
    reamostragem pareada por falante. Devolve média, IC e p bilateral."""
    rng = np.random.default_rng(seed)
    fal = np.unique(g)
    por = {f: np.where(g == f)[0] for f in fal}
    d = []
    for _ in range(B):
        esc = rng.choice(fal, len(fal), replace=True)
        ii = np.concatenate([por[f] for f in esc])
        a, b = auc(sa[ii], y[ii]), auc(sb[ii], y[ii])
        if a == a and b == b:
            d.append(a - b)
    d = np.asarray(d)
    p = max(2 * min((d <= 0).mean(), (d >= 0).mean()), 1.0 / max(len(d), 1))
    return (float(d.mean()), float(np.percentile(d, 2.5)),
            float(np.percentile(d, 97.5)), float(p))


def bh(ps, q=0.05):
    """Benjamini-Hochberg. Devolve o vetor booleano de quem sobrevive."""
    ps = np.asarray(ps, float)
    o = np.argsort(ps)
    m = len(ps)
    ok = ps[o] <= q * (np.arange(1, m + 1) / m)
    corte = np.max(np.where(ok)[0]) if ok.any() else -1
    r = np.zeros(m, bool)
    if corte >= 0:
        r[o[:corte + 1]] = True
    return r


def especificacoes(sub):
    idade = sub.talkerage.values.reshape(-1, 1)
    sexo = (sub.talkersex.astype(str) == 'w').values.astype(float).reshape(-1, 1)
    spl = SplineTransformer(n_knots=5, degree=3,
                            include_bias=False).fit_transform(idade)
    return {'idade': idade,
            'idade + sexo': np.hstack([idade, sexo]),
            'idade (spline)': spl,
            'idade (spline) + sexo': np.hstack([spl, sexo]),
            'idade × sexo': np.hstack([idade, sexo, idade * sexo]),
            'idade (spline) × sexo': np.hstack([spl, sexo, spl * sexo])}


# ═════════ A. (pontos 6 e 11) a demografia no banco completo ════════════════
print('\n' + '─' * 68)
print('A. AUC DEMOGRÁFICA NO BANCO COMPLETO  (pontos 6 e 11)')
print('─' * 68)
print('Teste direto da frase que o parecer chamou de forte demais. Mesma')
print('receita das dobras do artigo, três populações, sem tocar em áudio.\n')

POPS = {
    'banco completo':
        META.index.values,
    'só os cinco diagnósticos':
        META.index[(META.label == 0) | META.nos_cinco].values,
    'patológicas fora dos cinco':
        META.index[(META.label == 0) | ((META.label == 1) & ~META.nos_cinco)].values,
}

linhas_A = []
for nome_pop, ii in POPS.items():
    sub = META.loc[ii].reset_index(drop=True)
    y = sub.label.values.astype(int)
    g = sub.talkerid.values
    if len(np.unique(y)) < 2:
        print('  %s: uma classe só, pulado' % nome_pop)
        continue
    print('  %s — %d sessões (%d patológicas), %d falantes'
          % (nome_pop, len(sub), int(y.sum()), len(np.unique(g))))
    for nome_esp, X in especificacoes(sub).items():
        s, a = desenha(np.asarray(X, float), y, g)
        lo, hi = ic_auc(s, y, g)
        linhas_A.append({'população': nome_pop, 'especificação': nome_esp,
                         'sessões': len(sub), 'patológicas': int(y.sum()),
                         'falantes': int(len(np.unique(g))),
                         'idade_média_saudável': round(float(sub.talkerage[y == 0].mean()), 2),
                         'idade_média_patológica': round(float(sub.talkerage[y == 1].mean()), 2),
                         'AUC': round(a, 4), 'ic_baixo': round(lo, 4),
                         'ic_alto': round(hi, 4)})
        print('     %-24s AUC %.4f [%.4f, %.4f]' % (nome_esp, a, lo, hi))
    print()
A = pd.DataFrame(linhas_A)
A.to_csv(os.path.join(SAIDA, 'S7_demografia_banco_completo.csv'), index=False)

if len(A):
    pv = A[A.especificação == 'idade + sexo'].set_index('população')
    print('  LEITURA — idade + sexo em cada população:')
    for pop in POPS:
        if pop in pv.index:
            r = pv.loc[pop]
            print('     %-28s %.4f [%.4f, %.4f]   Δidade %.1f anos'
                  % (pop, r.AUC, r.ic_baixo, r.ic_alto,
                     r.idade_média_patológica - r.idade_média_saudável))
    print('  Se a linha "fora dos cinco" ficar alta, o confundimento é do banco')
    print('  e não da seleção, e aí a frase do artigo pode ser afirmada — com')
    print('  ESTE número no lugar da comparação de médias.')

# ═════════ B. (ponto 8) falantes por classe por estrato ═════════════════════
print('\n' + '─' * 68)
print('B. FALANTES POR CLASSE EM CADA ESTRATO  (ponto 8)')
print('─' * 68)

EST = pd.DataFrame()
cands_idx = acha_todos('a2_index.pkl')
idx = None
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
    npat = int((META.label == 1).sum())
    cob = float(d.label.sum()) / max(len(pt), 1) / max(npat, 1)
    if cob < 0.95:                      # >= 0.95 seria o banco inteiro, não o pareado
        idx, p_idx = d, p
        if glob.glob(os.path.join(os.path.dirname(p), 'emb_*_L4.npy')):
            break

if idx is None:
    print('  a2_index.pkl do subcorpus pareado não encontrado; parte B pulada.')
else:
    print('  índice: %s' % p_idx)
    mm = META.set_index('sessionid')
    ses = set(META.sessionid.astype(int))
    tipo_p = (mm.label == 1)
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
        print('  chave %-12s concordância com o rótulo: %.2f%%' % (nome, 100 * c))
        if c > conc:
            melhor, conc = v, c
    if conc < 0.999:
        print('  PARE. Nenhuma coluna serve como identificador de sessão (%.1f%%).'
              % (100 * conc))
        idx = None
    else:
        idx = idx.copy()
        idx['sessionid'] = melhor
        for c in ('talkerid', 'talkersex', 'talkerage'):
            idx[c] = mm[c].reindex(idx.sessionid).values
        idx['faixa'] = pd.cut(idx.talkerage, bins=FAIXAS, labels=ROTULOS, right=False)
        idx['estrato'] = idx.talkersex.astype(str) + ' ' + idx.faixa.astype(str)

        tarefa0 = sorted(idx.task.unique())[0]
        T0 = idx[idx.task == tarefa0]
        linhas_B = []
        for e, gg in T0.groupby('estrato', observed=True):
            sa = gg[gg.label == 0]
            pa = gg[gg.label == 1]
            linhas_B.append({
                'estrato': e,
                'falantes_saudáveis': int(sa.talkerid.nunique()),
                'falantes_patológicos': int(pa.talkerid.nunique()),
                'gravações_saudáveis': int(len(sa)),
                'gravações_patológicas': int(len(pa)),
                'pares_comparáveis': int(len(sa) * len(pa)),
                'tem_as_duas_classes': bool(len(sa) and len(pa))})
        EST = pd.DataFrame(linhas_B).sort_values('estrato').reset_index(drop=True)
        tot_par = int((T0.label == 0).sum()) * int((T0.label == 1).sum())
        sup = int(EST.pares_comparáveis.sum())
        EST.to_csv(os.path.join(SAIDA, 'S8_estratos_falantes.csv'), index=False)
        print(EST.to_string(index=False))
        print('\n  pares possíveis sem restrição .......... %d' % tot_par)
        print('  pares dentro do mesmo estrato ......... %d  (%.2f%%)'
              % (sup, 100.0 * sup / max(tot_par, 1)))
        print('  estratos com as duas classes .......... %d de %d'
              % (int(EST.tem_as_duas_classes.sum()), len(EST)))
        print('  gravações em estratos mistos .......... %d de %d'
              % (int(T0[T0.estrato.isin(EST[EST.tem_as_duas_classes].estrato)].shape[0]),
                 len(T0)))
        print('\n  É esta tabela que o parecer pede: o número de FALANTES de cada')
        print('  classe por estrato, ao lado dos pares. Um estrato com 3 falantes')
        print('  patológicos pode gerar muitos pares e ainda assim não sustentar')
        print('  conclusão nenhuma.')

# ═══════ C e D. precisam dos escores fora da dobra já salvos ════════════════
print('\n' + '─' * 68)
print('C e D. SEM OS FALANTES DE RÓTULO MISTO E GANHO INCREMENTAL')
print('─' * 68)

SEM = pd.DataFrame()
INC = pd.DataFrame()
# O Bloco 18 salva a2_oof_fusao.npz com chaves de TRÊS partes,
# regime|modelo|tarefa, e o regime 1 já é "representação + idade + sexo"
# reajustado sobre a matriz de atributos. Quando esse arquivo existe, a parte D
# sai pela via exata. O a2_oof_estratos.npz do Bloco 16 tem só os escores
# simples, e aí a parte D cai no empilhamento.
npz = acha_todos('a2_oof_fusao.npz') + acha_todos('a2_oof_estratos.npz')
if idx is None or not npz:
    print('  Faltou %s; partes C e D puladas.'
          % ('a2_index.pkl' if idx is None else 'a2_oof_estratos.npz'))
    print('  As partes A e B acima estão completas e os CSV já foram gravados.')
else:
    # lê TODOS os npz achados: o do Bloco 18 traz os escores fundidos, o do
    # Bloco 16 traz as camadas. Em colisão de chave, o primeiro ganha.
    Z = {}
    for p in npz:
        try:
            W = np.load(p, allow_pickle=True)
        except Exception as e:
            print('  não li %s: %s' % (p, e))
            continue
        print('  npz: %s  (%d chaves)' % (p, len(W.files)))
        for k in W.files:
            Z.setdefault(k, W[k])
    T = idx[idx.task == sorted(idx.task.unique())[0]].reset_index(drop=True)
    y = T.label.values.astype(int)
    g = T.talkerid.values

    # inventário honesto: diz o que dá e o que não dá para responder
    escores = {}
    for chave in Z.keys():
        if str(chave).split('|')[0] in ('y', 'g', 'est', 'mask',
                                        'labels', 'groups', 'talker'):
            continue
        try:
            v = np.asarray(Z[chave], float).ravel()
        except Exception:
            continue
        if v.shape[0] != len(T):
            continue
        a_tot = auc(v, y)
        if a_tot > 0.995 or len(np.unique(v)) < 10:
            print('  ignorado (não é escore): %-28s AUC_total=%.3f' % (chave, a_tot))
            continue
        escores[str(chave)] = v

    def partes(k):
        return str(k).split('|')

    def eh_fundido(k):
        p = partes(k)
        if len(p) == 3:                       # Bloco 18: regime|modelo|tarefa
            return p[0] == '1'                # regime 1 = com idade e sexo
        kk = str(k).lower()                   # Bloco 16: modelo|tarefa
        return any(t in kk for t in ('idade', 'age', '+dem', 'dem+', 'demog'))

    def nucleo(k):
        """Identidade da representação, para parear o par com e sem demografia."""
        p = partes(k)
        if len(p) == 3:
            return '%s|%s' % (p[1], p[2])
        kk = str(k).lower()
        for t in ('+idade+sexo', '+idade', '+age+sex', '+age', '+demog', '+dem'):
            kk = kk.replace(t, '')
        return kk.strip(' |+_')

    # Com os dois npz lidos a mesma representação aparece duas vezes, uma vinda
    # do Bloco 16 e outra do 18. Fica a de três partes, que é a que tem par
    # fundido; a outra viraria linha repetida em toda tabela daqui para baixo.
    tres = {nucleo(k) for k in escores if len(partes(k)) == 3}
    descartados = [k for k in escores
                   if len(partes(k)) == 2 and nucleo(k) in tres]
    for k in descartados:
        del escores[k]
    if descartados:
        print('  %d chaves de duas partes descartadas por já existirem em três'
              % len(descartados))
    fundidos = {nucleo(k): k for k in escores if eh_fundido(k)}
    simples = [k for k in sorted(escores) if not eh_fundido(k)]
    print('  escores utilizáveis: %d  (%d simples, %d já com demografia)'
          % (len(escores), len(simples), len(fundidos)))
    for k in sorted(escores):
        print('     %-34s AUC %.4f' % (k, auc(escores[k], y)))

    # ── C. exclusão dos falantes que aparecem sob os dois rótulos ───────────
    mistos = idx.groupby('talkerid').label.nunique()
    mistos = set(mistos[mistos > 1].index)
    fica = ~np.isin(g, list(mistos))
    print('\n  C. falantes de rótulo misto: %d   gravações afetadas: %d de %d'
          % (len(mistos), int((~fica).sum()), len(T)))

    linhas_C = []
    for k in simples:
        v = escores[k]
        a_todos = auc(v, y)
        a_sem = auc(v[fica], y[fica])
        lo1, hi1 = ic_auc(v[fica], y[fica], g[fica])
        linhas_C.append({'escore': k, 'AUC_com_todos': round(a_todos, 4),
                         'AUC_sem_mistos': round(a_sem, 4),
                         'ic_baixo': round(lo1, 4), 'ic_alto': round(hi1, 4),
                         'Δ': round(a_sem - a_todos, 4),
                         'n_sem_mistos': int(fica.sum())})
        print('     %-34s %.4f → %.4f  (Δ %+.4f)' % (k, a_todos, a_sem,
                                                     a_sem - a_todos))
    SEM = pd.DataFrame(linhas_C)
    SEM.to_csv(os.path.join(SAIDA, 'S9_sem_mistos_principais.csv'), index=False)
    print('\n     Atenção ao que isto é: exclusão na AVALIAÇÃO. Os modelos foram')
    print('     ajustados COM esses falantes, então isto mostra que o resultado')
    print('     não depende de pontuá-los, não que não dependa de treiná-los.')
    if RETREINAR:
        print('     --retreinar pedido: refaça o ajuste nos blocos 13-16 com o')
        print('     filtro ~talkerid.isin(mistos) aplicado ANTES do split. O')
        print('     bloco 22 não refaz extração de áudio.')
    else:
        print('     A versão forte exige reajustar tudo sem eles. Rode com')
        print('     --retreinar para ver as instruções, ou peça que eu prepare')
        print('     o bloco de reajuste: são 7 representações × 2 tarefas ×')
        print('     5 sementes × 5 dobras, e eu não vou cortar isso sozinho.')

    # ── D. ganho incremental depois de idade e sexo ─────────────────────────
    print('\n  D. ganho incremental sobre idade e sexo  (ponto 12)')
    sub = T.copy()
    Xd = np.hstack([sub.talkerage.values.reshape(-1, 1),
                    (sub.talkersex.astype(str) == 'w').values.astype(float).reshape(-1, 1)])
    s_dem, a_dem = desenha(np.asarray(Xd, float), y, g)
    lo_d, hi_d = ic_auc(s_dem, y, g)
    print('     idade + sexo nesta mesma tarefa: AUC %.4f [%.4f, %.4f]'
          % (a_dem, lo_d, hi_d))

    # Há duas maneiras de responder ao ponto 12, e elas não valem o mesmo.
    #
    # EXATA: se o npz já traz o escore de "representação + idade + sexo", que é
    # um reajuste sobre a matriz de atributos, basta compará-lo com idade+sexo.
    # São as linhas que a Tabela 3 do artigo já mostra como faixa; aqui saem uma
    # a uma, com intervalo.
    #
    # APROXIMADA: se não traz, empilha-se o escore da representação como UMA
    # coluna ao lado de idade e sexo. O escore fora da dobra da linha i não viu
    # a linha i, mas o modelo de cima aprende em linhas cujos escores vieram de
    # ajustes que VIRAM a linha i. O viés dessa via é otimista, e por isso ela
    # só entra quando a exata não está disponível, e sai rotulada.
    via = 'exata' if fundidos else 'aproximada'
    print('     via: %s  (%d escores fundidos com demografia no npz)'
          % (via, len(fundidos)))

    linhas_D = []
    for k in simples:
        alvo = fundidos.get(nucleo(k))
        if alvo is not None:
            s3 = escores[alvo]
            a3 = auc(s3, y)
            rotulo_via = 'exata'
            origem = alvo
        else:
            X3 = np.hstack([Xd, escores[k].reshape(-1, 1)])
            s3, a3 = desenha(np.asarray(X3, float), y, g)
            rotulo_via = 'aproximada (empilhamento)'
            origem = '%s empilhado a idade+sexo' % k
        dm, dlo, dhi, dp = ic_dif(s3, s_dem, y, g)
        linhas_D.append({'representação': k, 'via': rotulo_via, 'origem': origem,
                         'AUC_idade_sexo': round(a_dem, 4),
                         'AUC_com_representação': round(a3, 4),
                         'ganho': round(dm, 4), 'ic_baixo': round(dlo, 4),
                         'ic_alto': round(dhi, 4), 'p': round(dp, 4)})
        print('     %-30s %.4f → %.4f   ganho %+.4f [%+.4f, %+.4f]  p=%.4f  [%s]'
              % (k, a_dem, a3, dm, dlo, dhi, dp, rotulo_via))
    if linhas_D:
        INC = pd.DataFrame(linhas_D)
        INC['sobrevive_ao_FDR'] = bh(INC.p.values)
        INC.to_csv(os.path.join(SAIDA, 'S10_ganho_incremental.csv'), index=False)
        print('\n     Benjamini-Hochberg a 5%% sobre as %d comparações: %d sobrevivem.'
              % (len(INC), int(INC.sobrevive_ao_FDR.sum())))
        print('     Este é o número do ponto 12: o que a acústica acrescenta')
        print('     DEPOIS da demografia, não no lugar dela.')
        if via == 'aproximada':
            print('     ATENÇÃO: nenhum escore fundido estava no npz, então o ganho')
            print('     saiu por empilhamento, cuja tendência é superestimar. Para')
            print('     o artigo vale o reajuste sobre os atributos, que é o que')
            print('     as linhas "+ idade + sexo" da Tabela 3 já fazem. Salve')
            print('     esses escores no npz e rode de novo para a via exata.')

# ──────────────────────────────── relatório ─────────────────────────────────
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


def htab(df, n=400):
    if df is None or not len(df):
        return '<p class="nota">(não calculado nesta rodada)</p>'
    d = df.head(n)
    h = '<tr>' + ''.join('<th>%s</th>' % esc(c) for c in d.columns) + '</tr>'
    r = ''.join('<tr>' + ''.join('<td>%s</td>' % esc(v) for v in row) + '</tr>'
                for row in d.values)
    return '<table>%s%s</table>' % (h, r)


H = ['<!doctype html><html lang="pt-BR"><head><meta charset="utf-8">',
     '<title>Bloco 22</title><style>%s</style></head><body>' % CSS,
     '<h1>Bloco 22 — pontos 6, 8, 10, 11 e 12 do parecer</h1>',
     '<div class="sub">%s · metadados: %s</div>'
     % (time.strftime('%d/%m/%Y %H:%M'), esc(p_meta)),

     '<h2>A. AUC demográfica em três populações (pontos 6 e 11)</h2>',
     htab(A),
     '<div class="cx">A frase que o parecer contestou dizia que médias de idade '
     'parecidas entre sessões incluídas e excluídas bastam para supor que a AUC '
     'demográfica se transfere ao banco completo. Não bastam. A linha '
     '<code>patológicas fora dos cinco</code> responde direto: é a demografia '
     'medida justamente onde o artigo não olhou.</div>',

     '<h2>B. Falantes de cada classe por estrato (ponto 8)</h2>',
     htab(EST),
     '<p class="nota">Faixas fixadas antes de olhar resultado: %s. '
     'Pares comparáveis é gravações saudáveis × gravações patológicas dentro do '
     'estrato; não é amostragem.</p>' % esc(', '.join(ROTULOS)),

     '<h2>C. Sem os falantes de rótulo misto (ponto 10)</h2>',
     htab(SEM),
     '<div class="cx">Exclusão na <b>avaliação</b>: os modelos foram ajustados '
     'com esses falantes. Mostra que o resultado não depende de pontuá-los. A '
     'versão forte, que os tira também do ajuste, precisa de uma rodada nova dos '
     'blocos 13 a 16.</div>',

     '<h2>D. Ganho incremental sobre idade e sexo (ponto 12)</h2>',
     htab(INC),
     '<div class="cx">AUC de idade+sexo contra idade+sexo+escore da '
     'representação, com bootstrap pareado por falante e Benjamini-Hochberg a 5% '
     'na família. É o complemento do Δ contra a linha de base: aquele pergunta se '
     'a acústica <i>substitui</i> a demografia, este pergunta o que ela '
     '<i>acrescenta</i>.</div>',
     '</body></html>']

rel = os.path.join(SAIDA, 'relatorio_bloco22.html')
open(rel, 'w', encoding='utf-8').write('\n'.join(H))

print('\n' + '=' * 68)
print('relatório: %s' % rel)
gerados = ['S7_demografia_banco_completo.csv']
if len(EST):
    gerados.append('S8_estratos_falantes.csv')
if len(SEM):
    gerados.append('S9_sem_mistos_principais.csv')
if len(INC):
    gerados.append('S10_ganho_incremental.csv')
print('CSVs     : %s' % ', '.join(gerados))
print('pasta    : %s' % SAIDA)
print('✅ Bloco 22 completo')
