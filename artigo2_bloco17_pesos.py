#!/usr/bin/env python3
# ═══════════════════════════════════════════════════════════════
# ARTIGO 2 — BLOCO 17
# O estrato que manda no resultado
#
# Na tabela do Bloco 16, um único estrato — mulheres com menos de
# 25 anos, 294 saudáveis contra 30 patológicas — concentra 42% dos
# pares comparáveis. Um resultado estratificado que depende quase
# pela metade de um grupo só não é um resultado controlado: é um
# resultado sobre aquele grupo.
#
# Este bloco não recalcula nada. Lê os escores fora da dobra que o
# Bloco 16 gravou e recompõe a mesma estatística de três formas:
#
#   1. O contraste DENTRO de cada estrato, um por um.
#   2. Deixando um estrato de fora por vez, para ver se algum
#      sozinho sustenta ou derruba a conclusão.
#   3. Com pesos iguais entre estratos, em vez de pesos
#      proporcionais ao número de pares — assim nenhum grupo
#      domina por ser grande.
#
# Roda em segundos. Precisa de a2_oof_estratos.npz, gravado pelo
# Bloco 16.
# ═══════════════════════════════════════════════════════════════
import os, sys, json, glob, time, platform, html as _html, numpy as np
from scipy.stats import rankdata

ALVO = 'a2_oof_estratos.npz'
def acha():
    c = []
    if len(sys.argv) > 1: c.append(sys.argv[1])
    c += [os.getcwd(), os.path.join(os.getcwd(), 'artigo2_saida'),
          os.path.join(os.getcwd(), 'svd_cache', 'artigo2_saida')]
    for d in c:
        p = d if d.endswith('.npz') else os.path.join(d, ALVO)
        if os.path.exists(p): return p
    for raiz, _, arqs in os.walk(os.path.expanduser('~')):
        if ALVO in arqs: return os.path.join(raiz, ALVO)
    return None
CAM = acha()
if CAM is None:
    print('Não achei %s. Rode o Bloco 16 primeiro, ou passe o caminho:\n'
          '    python %s C:\\caminho\\para\\%s' % (ALVO, os.path.basename(sys.argv[0]), ALVO))
    sys.exit(1)
SAIDA = os.path.dirname(CAM)
z = np.load(CAM, allow_pickle=True)
TAREFAS = ('vogal', 'frase')
MODELOS = ['hubert', 'wav2vec2pt', 'wavlm']
ROTULO = {'hubert': 'HuBERT', 'wav2vec2pt': 'wav2vec 2.0', 'wavlm': 'WavLM'}
EMBL = [t for t in MODELOS if '%s|vogal' % t in z.files]
Y   = {tk: (z['y|%s' % tk], z['g|%s' % tk]) for tk in TAREFAS}
EST = {tk: z['est|%s' % tk].astype(str) for tk in TAREFAS}
M   = {tuple(f.split('|')): z[f] for f in z.files if not f.split('|')[0] in ('y', 'g', 'est')}
B = 2000
print('escores lidos de %s' % CAM)
print('modelos: %s | %d gravações por tarefa' % (', '.join(ROTULO[t] for t in EMBL),
                                                 len(Y['vogal'][0])))

def auc_e(s, y, est, quais=None, pesos_iguais=False):
    """AUC estratificada. quais = estratos a incluir. Com
    pesos_iguais, cada estrato contribui igualmente, em vez de
    proporcionalmente ao número de pares."""
    nums, dens = [], []
    for e in np.unique(est):
        if quais is not None and e not in quais: continue
        m = est == e
        ip, ineg = np.where(m & (y == 1))[0], np.where(m & (y == 0))[0]
        if not len(ip) or not len(ineg): continue
        v = np.concatenate([s[ip], s[ineg]]); r = rankdata(v)
        nums.append(r[:len(ip)].sum() - len(ip) * (len(ip) + 1) / 2.0)
        dens.append(float(len(ip) * len(ineg)))
    if not dens: return float('nan')
    if pesos_iguais: return float(np.mean([n / d for n, d in zip(nums, dens)]))
    return float(sum(nums) / sum(dens))

def boot_e(sa, sb, y, est, g, quais=None, pesos_iguais=False, B=B, seed=42):
    rng = np.random.default_rng(seed)
    spk = np.unique(g); ii = {s: np.where(g == s)[0] for s in spk}; d = []
    for _ in range(B):
        smp = rng.choice(spk, len(spk), replace=True)
        j = np.concatenate([ii[s] for s in smp])
        a = auc_e(sa[j], y[j], est[j], quais, pesos_iguais)
        b = auc_e(sb[j], y[j], est[j], quais, pesos_iguais)
        if a == a and b == b: d.append(a - b)
    d = np.array(d); lo, hi = np.percentile(d, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)

def inter_e(t, quais=None, pesos_iguais=False, B=B, seed=42):
    yv, yf = Y['vogal'][0], Y['frase'][0]
    gv, gf = Y['vogal'][1], Y['frase'][1]
    ev, ef = EST['vogal'], EST['frase']
    com = np.intersect1d(np.unique(gv), np.unique(gf))
    iv = {s: np.where(gv == s)[0] for s in com}
    jf = {s: np.where(gf == s)[0] for s in com}
    rng = np.random.default_rng(seed); dd = []
    for _ in range(B):
        smp = rng.choice(com, len(com), replace=True)
        a = np.concatenate([iv[s] for s in smp]); b = np.concatenate([jf[s] for s in smp])
        cv = (auc_e(M[(t, 'vogal')][a], yv[a], ev[a], quais, pesos_iguais)
              - auc_e(M[('egemaps', 'vogal')][a], yv[a], ev[a], quais, pesos_iguais))
        cf = (auc_e(M[(t, 'frase')][b], yf[b], ef[b], quais, pesos_iguais)
              - auc_e(M[('egemaps', 'frase')][b], yf[b], ef[b], quais, pesos_iguais))
        if cv != cv or cf != cf: continue
        dd.append(cf - cv)
    d = np.array(dd); lo, hi = np.percentile(d, [2.5, 97.5])
    p = max(2 * min((d <= 0).mean(), (d >= 0).mean()), 1.0 / max(len(d), 1))
    return float(d.mean()), float(lo), float(hi), float(p)

_CSS_ = """
:root{color-scheme:dark}
body{background:#0c0d10;color:#e9ecef;margin:0;padding:28px 18px;
font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
.wrap{max-width:1100px;margin:0 auto}
h1{color:#ff7a1a;font-size:17px;letter-spacing:.06em;text-transform:uppercase;margin:0 0 4px}
.sub{color:#9aa3ad;font-size:12px;margin-bottom:22px;line-height:1.6}
.svdp{background:#14161a;border-left:4px solid #ff7a1a;border-radius:6px;padding:14px 18px;margin:12px 0}
.svdp.grave{border-left-color:#ff6b6b}
.svdp h3{margin:0 0 12px;color:#ff7a1a;font-size:13px;letter-spacing:.08em;text-transform:uppercase}
.svdp.grave h3{color:#ff6b6b}
table{border-collapse:collapse;width:100%}
th{text-align:right;color:#ff9d52;border-bottom:1px solid #3a3f47;padding:6px 10px;font-weight:600;font-size:13px}
th:first-child,td:first-child{text-align:left}
td{padding:5px 10px;border-bottom:1px solid #22262c;text-align:right;font-size:13px}
tr:last-child td{border-bottom:none}
.note{color:#9aa3ad;font-size:12px;margin-top:12px;line-height:1.55}
.kv{font-size:13px;line-height:1.8}.kv b{color:#ffd7b0}
.sig{color:#7ddf8f}.nsig{color:#9aa3ad}.alert{color:#ff6b6b}
@media(max-width:640px){td,th{padding:4px 6px;font-size:12px}}
"""
HTML = ['<!doctype html><html lang="pt-BR"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<title>Artigo 2 · Bloco 17</title><style>' + _CSS_ + '</style></head>'
        '<body><div class="wrap"><h1>Artigo 2 · o estrato que manda no resultado</h1>'
        '<div class="sub">' + time.strftime('%d/%m/%Y %H:%M') +
        ' · sem recálculo: escores do Bloco 16</div>']
def painel(t, h, grave=False):
    HTML.append('<div class="svdp%s"><h3>%s</h3>%s</div>' % (' grave' if grave else '', t, h))
def esc(v):
    """Rótulos de estrato como 'm <25' contêm '<' e o navegador os
    lê como início de etiqueta. Escapa o que vem dos dados, e deixa
    passar o que eu mesmo marquei com <b> ou <span>."""
    s = str(v)
    return s if ('<b>' in s or '<span' in s) else _html.escape(s)
def tabela(cols, rows):
    h = '<table><tr>' + ''.join('<th>%s</th>' % esc(c) for c in cols) + '</tr>'
    for r in rows: h += '<tr>' + ''.join('<td>%s</td>' % esc(c) for c in r) + '</tr>'
    return h + '</table>'
def cel3(d, lo, hi):
    return ('<span class="%s">%+.3f</span> [%+.3f, %+.3f]'
            % ('sig' if lo * hi > 0 else 'nsig', d, lo, hi))

ESTRATOS = sorted(np.unique(EST['frase']))
pesos = {}
for e in ESTRATOS:
    m = EST['frase'] == e
    pesos[e] = int((m & (Y['frase'][0] == 1)).sum()) * int((m & (Y['frase'][0] == 0)).sum())
tot = sum(pesos.values())

# 1. contraste dentro de cada estrato
linhas = []
for e in ESTRATOS:
    if not pesos[e]: continue
    cels = []
    for t in EMBL:
        cf = (auc_e(M[(t, 'frase')], *Y['frase'][:1], EST['frase'], {e})
              - auc_e(M[('egemaps', 'frase')], Y['frase'][0], EST['frase'], {e}))
        cels.append('%+.3f' % cf)
    m = EST['frase'] == e
    linhas.append([e, '%d' % (m & (Y['frase'][0] == 0)).sum(),
                   '%d' % (m & (Y['frase'][0] == 1)).sum(),
                   '%.0f%%' % (100 * pesos[e] / tot)] + cels)
painel('Contraste na frase, dentro de cada estrato',
       tabela(['Estrato', 'saudáveis', 'patológicos', 'peso'] + [ROTULO[t] for t in EMBL],
              linhas)
       + '<div class="note">Embedding menos eGeMAPS, calculado só com os pares daquele '
         'estrato. Sem intervalo: em vários estratos há poucas dezenas de casos de um dos '
         'lados, e um intervalo ali seria mais largo que informativo. O que importa é o '
         'sinal: se ele for positivo na maioria dos estratos, o resultado agregado não vem '
         'de um grupo só.</div>')

# 2. deixando um estrato de fora
linhas = []
todos = set(e for e in ESTRATOS if pesos[e])
for fora in sorted(todos):
    quais = todos - {fora}
    cels = []
    for t in EMBL:
        d, lo, hi, p = inter_e(t, quais)
        cels.append(cel3(d, lo, hi))
    linhas.append(['sem %s' % fora, '%.0f%%' % (100 * pesos[fora] / tot)] + cels)
cels = [cel3(*inter_e(t)[:3]) for t in EMBL]
linhas.append(['<b>todos os estratos</b>', '<b>100%</b>'] + ['<b>%s</b>' % c for c in cels])
painel('Interação, deixando um estrato de fora por vez',
       tabela(['Excluído', 'peso do excluído'] + [ROTULO[t] for t in EMBL], linhas)
       + '<div class="note">Se a linha de um estrato pesado mudar muito o resultado, a '
         'conclusão depende daquele grupo e isso tem de ser dito. Se todas as linhas ficarem '
         'próximas, o agregado é robusto.</div>')

# 3. pesos iguais entre estratos
linhas = []
for t in EMBL:
    a = inter_e(t); b = inter_e(t, pesos_iguais=True)
    linhas.append([ROTULO[t], cel3(*a[:3]), cel3(*b[:3]), '%+.3f' % (b[0] - a[0])])
painel('Interação com pesos iguais entre estratos',
       tabela(['Modelo', 'peso por número de pares', 'peso igual por estrato', 'diferença'],
              linhas)
       + '<div class="note">Com pesos iguais, o estrato de mulheres jovens deixa de valer por '
         'quarenta por cento e passa a valer o mesmo que os outros. É a média não ponderada '
         'dos contrastes dentro de estrato, e é o que se reporta quando a composição da '
         'amostra não representa a população de interesse.</div>')

vals = {t: [inter_e(t, todos - {e})[0] for e in sorted(todos)] for t in EMBL}
sinais = {t: sum(1 for v in vals[t] if v > 0) for t in EMBL}
estavel = all(sinais[t] == len(todos) for t in EMBL)
painel('Veredito',
       '<div class="kv">%s</div><div class="note" style="margin-top:14px">%s</div>'
       % (' · '.join('%s: positivo em <b>%d de %d</b> exclusões'
                     % (ROTULO[t], sinais[t], len(todos)) for t in EMBL),
          'Nenhum estrato isolado sustenta o resultado: a interação continua positiva em '
          'todas as exclusões, para todos os modelos.' if estavel else
          '<span class="alert">A conclusão muda de sinal quando algum estrato é '
          'excluído.</span> O resultado agregado depende da composição da amostra e precisa '
          'ser reportado por estrato, não como número único.'), not estavel)
HTML.append('</div></body></html>')
rel = os.path.join(SAIDA, 'relatorio_bloco17.html')
open(rel, 'w', encoding='utf-8').write('\n'.join(HTML))
json.dump({'pesos': {k: int(v) for k, v in pesos.items()},
           'interacao_por_exclusao': {ROTULO[t]: [float(v) for v in vals[t]] for t in EMBL},
           'interacao_peso_igual': {ROTULO[t]: list(inter_e(t, pesos_iguais=True))
                                    for t in EMBL}},
          open(os.path.join(SAIDA, 'T12_estratos_peso.json'), 'w'), indent=1)
print('─' * 64)
for t in EMBL:
    a = inter_e(t); b = inter_e(t, pesos_iguais=True)
    print('%-12s pares %+.3f [%+.3f, %+.3f]   peso igual %+.3f [%+.3f, %+.3f]'
          % (ROTULO[t], a[0], a[1], a[2], b[0], b[1], b[2]))
print('─' * 64)
print('relatório: %s' % rel)
print('✅ Bloco 17 completo')
