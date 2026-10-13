#!/usr/bin/env python3
# ═══════════════════════════════════════════════════════════════
# ARTIGO 2 — BLOCO 19
# Tabela suplementar de diagnóstico, sobre o subcorpus pareado
#
# O parecer pede, e com razão, que "patológico" seja definido: quais
# diagnósticos, quantos por diagnóstico, como se definiu "saudável",
# se há patologias múltiplas, e se há diagnósticos tipicamente
# associados à idade.
#
# A última pergunta é a que interessa, porque separa duas leituras:
#
#   A) o confundidor de idade vem de alguns diagnósticos que trazem
#      pacientes mais velhos; ou
#   B) ele é estrutural ao recrutamento — controles jovens contra
#      pacientes de clínica de todas as idades.
#
# Se for A, basta reponderar por diagnóstico. Se for B, não há
# reponderação que resolva, e o achado do artigo é mais forte.
#
# Não há ajuste de modelo aqui. É só juntar o índice aos metadados e
# contar: roda em segundos. Saída em três formatos — tabela no
# relatório, figura das distribuições etárias, e CSV para colar no
# manuscrito.
#
# COMO RODAR
#     python artigo2_bloco19_diagnosticos.py
#     python artigo2_bloco19_diagnosticos.py C:\caminho\da\pasta
#
# Precisa de a2_index.pkl e svd_information.csv. Nada mais.
# ═══════════════════════════════════════════════════════════════
import os, sys, json, glob, time, html as _html, numpy as np, pandas as pd

MIN_N = 10          # grupos menores vão para "demais diagnósticos"
FAIXA_EIXO = (18, 90)

def acha(nome, extra=()):
    c = list(extra)
    if len(sys.argv) > 1: c.append(sys.argv[1])
    c += [os.getcwd(), os.path.join(os.getcwd(), 'svd_cache'),
          os.path.join(os.getcwd(), 'artigo2'),
          os.path.join(os.getcwd(), 'artigo2', 'svd_cache'),
          os.path.expanduser('~')]
    for d in c:
        p = os.path.join(d, nome)
        if os.path.exists(p): return p
    for raiz, _, arqs in os.walk(os.path.expanduser('~')):
        if nome in arqs: return os.path.join(raiz, nome)
    return None

def acha_todos(nome):
    """Todos os caminhos com esse nome, sem repetir, começando pelos prováveis."""
    c, vistos = [], set()
    if len(sys.argv) > 1: c.append(sys.argv[1])
    c += [os.getcwd(), os.path.join(os.getcwd(), 'svd_cache'),
          os.path.join(os.getcwd(), 'artigo2'),
          os.path.join(os.getcwd(), 'artigo2', 'svd_cache')]
    achados = []
    for d in c:
        p = os.path.join(d, nome)
        if os.path.exists(p):
            r = os.path.realpath(p)
            if r not in vistos: vistos.add(r); achados.append(p)
    for raiz, _, arqs in os.walk(os.path.expanduser('~')):
        if nome in arqs:
            p = os.path.join(raiz, nome); r = os.path.realpath(p)
            if r not in vistos: vistos.add(r); achados.append(p)
    return achados

# ───────────────────────────────── escolha do índice ─────────────────────────
# A máquina tem mais de um a2_index.pkl: o da base inteira e o do subcorpus
# pareado. Em vez de pegar o primeiro, examina todos e escolhe o pareado pelo
# que ele é — tarefas equilibradas e cobertura parcial das patológicas da base.
cands_idx = acha_todos('a2_index.pkl')
if not cands_idx:
    print('Não achei a2_index.pkl. Passe a pasta:\n'
          '    python %s C:\\caminho\\da\\pasta' % os.path.basename(sys.argv[0])); sys.exit(1)

p_meta = acha_todos('svd_information.csv')
p_meta = ([p for p in p_meta if os.path.dirname(p) in
           {os.path.dirname(c) for c in cands_idx}] + p_meta)[0] if p_meta else None
if p_meta is None:
    print('Não achei svd_information.csv. Coloque-o junto do a2_index.pkl.'); sys.exit(1)
META = pd.read_csv(p_meta, index_col=0).dropna(subset=['talkerage']).copy()
_npat = int((META.sessiontype == 'p').sum())

print('metadados: %s\n' % p_meta)
print('índices a2_index.pkl encontrados: %d' % len(cands_idx))
print('   %-6s %-8s %-9s %-9s %s' % ('linhas', 'tarefas', 'sessões', 'cobert.', 'caminho'))
perfis = []
for p in cands_idx:
    try: d = pd.read_pickle(p)
    except Exception as e:
        print('   %-6s %-8s %-9s %-9s %s  (ilegível: %s)'
              % ('?', '?', '?', '?', p, e)); continue
    pt = d.task.value_counts().sort_index() if 'task' in d.columns else pd.Series(dtype=int)
    ns = d.speaker_id.nunique() if 'speaker_id' in d.columns else len(d)
    npa = int(d.label.sum()) if 'label' in d.columns else -1
    cob = (npa / _npat) if npa >= 0 and _npat else float('nan')
    # cada sessão aparece uma vez por tarefa, daí a divisão
    cob = cob / max(len(pt), 1)
    eq = len(pt) >= 2 and pt.nunique() == 1
    perfis.append({'p': p, 'n': len(d), 'eq': eq, 'ns': ns, 'cob': cob,
                   'pt': ', '.join('%s=%d' % (k, v) for k, v in pt.items()),
                   'emb': bool(glob.glob(os.path.join(os.path.dirname(p), 'emb_*_L4.npy')))})
    print('   %-6d %-8s %-9d %-9s %s%s'
          % (len(d), 'ok' if eq else 'DESIG.', ns,
             ('%.0f%%' % (100 * cob)) if cob == cob else '?', p,
             '  [tem embeddings]' if perfis[-1]['emb'] else ''))

# serve quem tem as duas tarefas equilibradas e NÃO cobre quase toda a base;
# entre os que servem, prefere o que está na pasta dos embeddings
bons = [q for q in perfis if q['eq'] and q['cob'] == q['cob'] and q['cob'] < 0.95]
if not bons:
    print('\n' + '*' * 68)
    print('PARE. Nenhum dos %d índices é o do subcorpus pareado.' % len(perfis))
    print('Todos ou têm tarefas desequilibradas, ou cobrem ~100%% das %d sessões'
          % _npat)
    print('patológicas da base — isto é, são o índice da base inteira.')
    print('O subcorpus de 1.260 por tarefa está em algum a2_index.pkl que este')
    print('script não alcançou. Localize-o e aponte a pasta:')
    print('   dir /b /s a2_index.pkl')
    print('   python %s C:\\pasta\\que\\contem\\o\\certo'
          % os.path.basename(sys.argv[0]))
    print('*' * 68)
    sys.exit(1)
bons.sort(key=lambda q: (not q['emb'], -q['n']))
p_idx = bons[0]['p']
DIR = os.path.dirname(p_idx)
SAIDA = os.path.join(DIR, 'artigo2_saida'); os.makedirs(SAIDA, exist_ok=True)
print('\nescolhido: %s' % p_idx)
print('           %s | %d sessões distintas | cobertura %.0f%%'
      % (bons[0]['pt'], bons[0]['ns'], 100 * bons[0]['cob']))
if len(bons) > 1:
    print('           (outros %d também serviriam; preferi o da pasta dos '
          'embeddings)' % (len(bons) - 1))

idx = pd.read_pickle(p_idx)
META['talkerage'] = META.talkerage.astype(float)
META['pathologies'] = META.pathologies.fillna('').astype(str)

def so_digitos(v):
    d = ''.join(ch for ch in str(v) if ch.isdigit())
    return int(d) if d else -1

# ──────────────────────────── escolha da chave de junção ─────────────────────
# talkerid e sessionid são ambos inteiros pequenos na mesma faixa, então "existe
# na lista de sessões" não distingue chave certa de chave errada: as duas dão
# 100%. O critério que decide é semântico — o índice já traz o label dos blocos
# anteriores e os metadados traem o sessiontype; com a chave certa os dois
# concordam em todas as linhas. Com a chave errada, não.
mm = META.set_index('sessionid')
ses = set(META.sessionid.astype(int))
tipo_p = (mm.sessiontype == 'p')
tem_task = 'task' in idx.columns

cands = {}
if 'speaker_id' in idx.columns:
    cands['speaker_id'] = np.array([so_digitos(v) for v in idx.speaker_id.values])
if 'wav' in idx.columns:
    base = [os.path.basename(str(w)) for w in idx.wav.values]
    cands['wav (antes do -)'] = np.array([so_digitos(b.split('-')[0]) for b in base])
    cands['wav (inteiro)'] = np.array([so_digitos(os.path.splitext(b)[0]) for b in base])
for col in ('sessionid', 'session_id', 'sid', 'talkerid', 'talker_id'):
    if col in idx.columns:
        cands[col] = np.array([so_digitos(v) for v in idx[col].values])

tem_label = 'label' in idx.columns
print('\nchave de junção — candidatas:')
print('   %-18s %-8s %-10s %-22s' % ('coluna', 'existe', 'concorda', 'distintos/tarefa'))
aval = []
for nome, v in cands.items():
    dentro = np.isin(v, list(ses))
    cob = float(dentro.mean())
    if tem_label and dentro.any():
        esperado = tipo_p.reindex(v).values          # NaN onde não casou
        ok = (esperado[dentro] == (idx.label.values[dentro] == 1))
        conf = float(np.mean(ok))
    else:
        conf = float('nan')
    if tem_task:
        dis = sorted({int(pd.Series(v[(idx.task == t).values]).nunique())
                      for t in idx.task.unique()})
        dis_s = '/'.join(str(x) for x in dis)
    else:
        dis_s = str(int(pd.Series(v).nunique()))
    aval.append({'nome': nome, 'v': v, 'cob': cob, 'conf': conf, 'dis': dis_s})
    print('   %-18s %-8s %-10s %-22s'
          % (nome, '%.0f%%' % (100 * cob),
             ('%.1f%%' % (100 * conf)) if conf == conf else '—', dis_s))

if not tem_label:
    print('\nO índice não tem a coluna label; não há como verificar a junção.')
    sys.exit(1)
aval.sort(key=lambda q: (-(q['conf'] if q['conf'] == q['conf'] else -1), -q['cob']))
esc = aval[0]
melhor, taxa, concord = esc['v'], esc['cob'], esc['conf']
print('escolhida: %s  (concordância label x sessiontype: %.2f%%)'
      % (esc['nome'], 100 * concord))

if concord < 0.999:
    print('\n' + '*' * 68)
    print('PARE. O CSV NÃO FOI GERADO. Nenhuma coluna do índice serve como')
    print('identificador de sessão dos metadados. A melhor candidata, %s,'
          % esc['nome'])
    print('discorda do rótulo em %.1f%% das linhas — ou seja, a junção estaria'
          % (100 * (1 - concord)))
    print('atribuindo o diagnóstico de uma sessão a outra. Qualquer tabela saída')
    print('daí seria ficção, por isso não gravei nada.')
    print('Arquivo usado: %s' % p_idx)
    print('O índice precisa carregar o sessionid do SVD. As colunas que ele tem:')
    print('   %s' % ', '.join(map(str, idx.columns)))
    print('*' * 68)
    with open(os.path.join(SAIDA, 'S1_procedencia.txt'), 'w', encoding='utf-8') as f:
        f.write('VEREDITO: REPROVADO - junção inverificável\nindice: %s\n'
                'colunas: %s\ncandidatas:\n%s\n'
                % (p_idx, ', '.join(map(str, idx.columns)),
                   '\n'.join('  %-18s existe %.0f%% concorda %s distintos %s'
                             % (q['nome'], 100 * q['cob'],
                                ('%.1f%%' % (100 * q['conf'])) if q['conf'] == q['conf'] else '-',
                                q['dis']) for q in aval)))
    sys.exit(1)

idx = idx.copy(); idx['sessionid'] = melhor
for c in ('talkerid', 'talkersex', 'talkerage', 'pathologies'):
    idx[c] = mm[c].reindex(idx.sessionid).values
# uma linha por sessão (vogal e frase compartilham a sessão)
S = idx.drop_duplicates('sessionid')[['sessionid', 'talkerid', 'talkersex',
                                      'talkerage', 'pathologies', 'label']]
sa, pa = S[S.label == 0], S[S.label == 1]
print('subcorpus: %d sessões (%d saudáveis, %d patológicas), %d falantes'
      % (len(S), len(sa), len(pa), S.talkerid.nunique()))
if tem_task:
    esperado_ses = max(int((idx.task == t).sum()) for t in idx.task.unique())
    if len(S) < esperado_ses:
        print('ATENÇÃO: %d sessões distintas para %d gravações por tarefa — %d '
              'identificadores colidem.' % (len(S), esperado_ses, esperado_ses - len(S)))
print()

# ---------------------------------------------------------------- procedência
# Tudo o que identifica esta execução vai para um arquivo ao lado do CSV, para
# que a procedência viaje junto com o resultado e não dependa do terminal.
por_tarefa = idx.task.value_counts().sort_index() if 'task' in idx.columns \
             else pd.Series(dtype=int)
pb = META[META.sessiontype == 'p'].copy()
pb['pathologies'] = pb.pathologies.fillna('').astype(str)
n_base = pb.groupby('pathologies').size()
n_sub = pa.groupby('pathologies').size()
# 'sub' colidiria com DataFrame.sub, o método de subtração.
comp = pd.DataFrame({'n_subcorpus': n_sub,
                     'n_base': n_base.reindex(n_sub.index)}).fillna(0)
cobertura = len(pa) / max(len(pb), 1)
iguais = comp[(comp['n_subcorpus'] >= 10) & (comp['n_subcorpus'] == comp['n_base'])]

proc = ['PROCEDÊNCIA DA EXECUÇÃO  (%s)' % time.strftime('%Y-%m-%d %H:%M:%S'),
        'script      : %s' % os.path.abspath(sys.argv[0]),
        'índice      : %s' % p_idx,
        'metadados   : %s' % p_meta,
        'linhas idx  : %d' % len(idx),
        'por tarefa  : %s' % ', '.join('%s=%d' % (k, v) for k, v in por_tarefa.items()),
        'sessões     : %d (%d saudáveis, %d patológicas)' % (len(S), len(sa), len(pa)),
        'falantes    : %d' % S.talkerid.nunique(),
        'base inteira: %d patológicas  ->  cobertura %.1f%%'
        % (len(pb), 100 * cobertura),
        'grupos com n igual ao da base (n>=10): %d' % len(iguais)]
print('\n'.join(proc[4:]))

def grava_proc(veredito):
    with open(os.path.join(SAIDA, 'S1_procedencia.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(proc + ['', 'VEREDITO: ' + veredito]) + '\n')
    print('\nprocedência -> %s' % os.path.join(SAIDA, 'S1_procedencia.txt'))

# Conferência. O subcorpus pareado exige vogal E frase da mesma sessão, logo é
# necessariamente menor que o conjunto das patológicas da base. Cobertura perto
# de 100%, ou diagnósticos com a mesma contagem da base, significam a mesma
# coisa: o índice lido é a base inteira, não o subcorpus. Qualquer uma das duas
# condições, isolada, para a execução.
falhas = []
if cobertura >= 0.95:
    falhas.append('cobertura de %.1f%% das sessões patológicas da base; um '
                  'subcorpus pareado não pode conter quase todas.' % (100 * cobertura))
if len(iguais) >= 2:
    # Com a junção já verificada pelo rótulo, isto não é erro: significa que o
    # subcorpus contém esses grupos por inteiro. Mas num subconjunto de %.0f%%
    # escolhido ao acaso seria impossível, então a seleção é estruturada e isso
    # tem de aparecer no artigo como limitação.
    print('ATENÇÃO: %d diagnósticos (n>=10) estão no subcorpus por inteiro, '
          'somando %d das %d sessões patológicas.'
          % (len(iguais), int(iguais.n_subcorpus.sum()), len(pa)))
    print('         Num subconjunto de %.0f%% sorteado ao acaso isso seria '
          'impossível: a disponibilidade' % (100 * cobertura))
    print('         da bateria de vogais não é independente do diagnóstico. '
          'Entra como limitação.')
if len(por_tarefa) and por_tarefa.nunique() != 1:
    falhas.append('as tarefas têm contagens diferentes (%s); o índice não está pareado.'
                  % ', '.join('%s=%d' % (k, v) for k, v in por_tarefa.items()))
if falhas:
    grava_proc('REPROVADO - ' + ' | '.join(falhas))
    print()
    print('*' * 68)
    print('PARE. O CSV NÃO FOI GERADO. O índice lido não é o do subcorpus pareado.')
    for f in falhas: print('  - %s' % f)
    print('Arquivo usado: %s' % p_idx)
    print('Procure os outros índices na máquina:')
    print('   dir /b /s a2_index.pkl')
    print('e rode apontando a pasta certa:')
    print('   python %s C:\\caminho\\da\\pasta' % os.path.basename(sys.argv[0]))
    print('*' * 68)
    sys.exit(1)
grava_proc('APROVADO - subcorpus é %.1f%% das patológicas da base' % (100 * cobertura))

mult = pa.pathologies.str.contains(',')
g = pa.groupby('pathologies').agg(n=('sessionid', 'size'), falantes=('talkerid', 'nunique'),
                                  idade=('talkerage', 'mean'), dp=('talkerage', 'std'),
                                  fem=('talkersex', lambda s: (s == 'w').mean()))
g['dp'] = g.dp.fillna(0.0)
grandes = g[g.n >= MIN_N].sort_values('idade')
pequenos = g[g.n < MIN_N]
if len(grandes) == 0:
    # Nenhum grupo atinge o limiar: em vez de uma tabela vazia, mostra todos
    # e avisa — o limiar é de legibilidade, não de método.
    print('aviso: nenhum diagnóstico atinge %d sessões; a tabela lista todos os %d grupos.'
          % (MIN_N, len(g)))
    MIN_N = 1
    grandes = g.sort_values('idade'); pequenos = g.iloc[:0]
m_sa, dp_sa = sa.talkerage.mean(), sa.talkerage.std()
abaixo = int((grandes.idade < m_sa).sum())

# ───────────────────── contingência subcorpus x base, com os zeros ───────────
# Decide se a seleção do subcorpus é real ou artefato de chave. Grupo grande da
# base em zero exato no subcorpus é suspeito; espalhado entre 1 e MIN_N-1 é
# disponibilidade mesmo. Os zeros são o ponto, por isso entram na tabela.
cont = pd.DataFrame({'n_base': n_base}).join(pd.DataFrame({'n_subcorpus': n_sub}), how='left')
cont['n_subcorpus'] = cont.n_subcorpus.fillna(0).astype(int)
cont['frac'] = cont.n_subcorpus / cont.n_base
cont = cont.sort_values('n_base', ascending=False)
cont.reset_index().rename(columns={'pathologies': 'diagnosis'}).to_csv(
    os.path.join(SAIDA, 'S1_contingencia.csv'), index=False, float_format='%.3f')
gb = cont[cont.n_base >= MIN_N]
zerados = gb[gb.n_subcorpus == 0]
parciais = gb[(gb.n_subcorpus > 0) & (gb.n_subcorpus < gb.n_base)]
inteiros = gb[gb.n_subcorpus == gb.n_base]
print('contingência dos %d grupos com n>=%d na base:' % (len(gb), MIN_N))
print('   inteiros no subcorpus : %2d  (%d sessões)' % (len(inteiros), int(inteiros.n_subcorpus.sum())))
print('   parciais              : %2d  (%d de %d sessões)'
      % (len(parciais), int(parciais.n_subcorpus.sum()), int(parciais.n_base.sum())))
print('   ausentes por completo : %2d  (%d sessões perdidas)'
      % (len(zerados), int(zerados.n_base.sum())))
if len(parciais) == 0 and len(zerados) > 0:
    print('   >> TODO grupo está ou inteiro ou em zero, nenhum parcial. Isso é')
    print('      assinatura de chave de junção trocada, não de disponibilidade.')
elif len(parciais):
    print('   >> há grupos parciais, logo a seleção opera dentro dos grupos:')
    print('      %s' % ', '.join('%s %d/%d' % (i[:26], r.n_subcorpus, r.n_base)
                                 for i, r in parciais.head(6).iterrows()))

linhas = []
for k, r in grandes.iterrows():
    linhas.append([k, int(r.n), int(n_base.get(k, 0)), int(r.falantes),
                   '%.1f ± %.1f' % (r.idade, r.dp), '%.0f%%' % (100 * r.fem),
                   '<span class="%s">%+.1f</span>' % ('alert' if r.idade > m_sa else 'sig',
                                                      r.idade - m_sa)])
if len(pequenos):
    linhas.append(['<b>Demais diagnósticos (n &lt; %d, %d grupos)</b>' % (MIN_N, len(pequenos)),
                   '<b>%d</b>' % int(pequenos.n.sum()),
                   '<b>%d</b>' % int(n_base.reindex(pequenos.index).fillna(0).sum()),
                   '<b>%d</b>' % int(pequenos.falantes.sum()),
                   '<b>%.1f ± %.1f</b>' % (pequenos.idade.mean(), pequenos.idade.std()),
                   '<b>%.0f%%</b>' % (100 * (pequenos.fem * pequenos.n).sum() / pequenos.n.sum()),
                   '<b>%+.1f</b>' % (pequenos.idade.mean() - m_sa)])
linhas.append(['<b>Saudáveis (referência)</b>', '<b>%d</b>' % len(sa),
               '<b>%d</b>' % (META.sessiontype == 'n').sum(), '<b>%d</b>' % sa.talkerid.nunique(), '<b>%.1f ± %.1f</b>' % (m_sa, dp_sa),
               '<b>%.0f%%</b>' % (100 * (sa.talkersex == 'w').mean()), '<b>—</b>'])

# ─── figura: idade por diagnóstico ─────────────────────────────
def figura():
    """Um ponto (média) e um bigode (±1 DP) por diagnóstico, ordenados
    por idade. A faixa cinza é o grupo saudável. Uma série de dados só,
    então identidade vem da posição e do rótulo, não da cor."""
    W, L, R, T, linha = 1000, 290, 70, 34, 23
    H = T + linha * len(grandes) + 58
    x0, x1 = FAIXA_EIXO
    def X(a): return L + (a - x0) / (x1 - x0) * (W - L - R)
    s = ['<svg viewBox="0 0 %d %d" width="100%%" role="img" '
         'aria-label="Idade média por diagnóstico, com o grupo saudável como referência">' % (W, H)]
    # faixa do grupo saudável
    s.append('<rect x="%.1f" y="%d" width="%.1f" height="%d" fill="#9aa3ad" opacity="0.14"/>'
             % (X(m_sa - dp_sa), T - 8, X(m_sa + dp_sa) - X(m_sa - dp_sa), linha * len(grandes) + 6))
    s.append('<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" stroke="#9aa3ad" stroke-width="2" '
             'stroke-dasharray="4 3"/>' % (X(m_sa), T - 8, X(m_sa), T - 2 + linha * len(grandes)))
    s.append('<text x="%.1f" y="%d" fill="#9aa3ad" font-size="11" text-anchor="middle">'
             'saudáveis %.1f</text>' % (X(m_sa), T - 14, m_sa))
    # grade
    for a in range(20, 91, 10):
        s.append('<line x1="%.1f" y1="%d" x2="%.1f" y2="%.1f" stroke="#22262c" stroke-width="1"/>'
                 % (X(a), T - 8, X(a), T - 2 + linha * len(grandes)))
        s.append('<text x="%.1f" y="%d" fill="#6b7280" font-size="11" text-anchor="middle">%d</text>'
                 % (X(a), H - 24, a))
    s.append('<text x="%.1f" y="%d" fill="#9aa3ad" font-size="11" text-anchor="middle">'
             'idade (anos)</text>' % ((L + W - R) / 2, H - 6))
    for i, (k, r) in enumerate(grandes.iterrows()):
        y = T + linha * i + 10
        rot = k if len(k) <= 40 else k[:38] + '…'
        s.append('<text x="%d" y="%.1f" fill="#e9ecef" font-size="12" text-anchor="end">%s</text>'
                 % (L - 12, y + 4, _html.escape(rot)))
        lo, hi = max(x0, r.idade - r.dp), min(x1, r.idade + r.dp)
        s.append('<g><title>%s — n=%d, %.1f ± %.1f anos, %.0f%% feminino</title>'
                 % (_html.escape(k), int(r.n), r.idade, r.dp, 100 * r.fem))
        s.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="#ff7a1a" stroke-width="2" '
                 'stroke-linecap="round" opacity="0.55"/>' % (X(lo), y, X(hi), y))
        s.append('<circle cx="%.1f" cy="%.1f" r="5" fill="#ff7a1a" stroke="#14161a" '
                 'stroke-width="2"/>' % (X(r.idade), y))
        s.append('</g>')
        s.append('<text x="%.1f" y="%.1f" fill="#9aa3ad" font-size="11">n=%d</text>'
                 % (X(hi) + 10, y + 4, int(r.n)))
    s.append('</svg>')
    return ''.join(s)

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
        '<title>Artigo 2 · Bloco 19</title><style>' + _CSS_ + '</style></head>'
        '<body><div class="wrap"><h1>Artigo 2 · composição diagnóstica do subcorpus</h1>'
        '<div class="sub">%s · %d sessões, %d falantes · tabela suplementar e figura</div>'
        % (time.strftime('%d/%m/%Y %H:%M'), len(S), S.talkerid.nunique())]
def painel(t, h, grave=False):
    HTML.append('<div class="svdp%s"><h3>%s</h3>%s</div>' % (' grave' if grave else '', t, h))
def esc(v):
    s = str(v)
    return s if ('<b>' in s or '<span' in s) else _html.escape(s)
def tabela(cols, rows):
    h = '<table><tr>' + ''.join('<th>%s</th>' % esc(c) for c in cols) + '</tr>'
    for r in rows: h += '<tr>' + ''.join('<td>%s</td>' % esc(c) for c in r) + '</tr>'
    return h + '</table>'

painel('Tabela suplementar — composição diagnóstica',
       tabela(['Diagnóstico', 'Sessões (subcorpus)', 'Sessões (base)', 'Falantes',
               'Idade (média ± DP)', '% feminino', 'Dif. para os saudáveis'], linhas)
       + '<div class="note">Grupos com pelo menos %d sessões aparecem separados; os demais '
         'estão agregados. Diagnósticos são os rótulos da base como ela os distribui, sem '
         'reagrupamento clínico: %d das %d sessões patológicas (%.0f%%) listam mais de uma '
         'patologia e contam no rótulo combinado. "Saudável" é a sessão de tipo <i>n</i> da '
         'base, isto é, falante sem queixa registrada.</div>'
       % (MIN_N, int(mult.sum()), len(pa), 100 * mult.mean()))

painel('Idade por diagnóstico, contra o grupo saudável',
       figura()
       + '<div class="note">Ponto = idade média, bigode = ±1 desvio padrão, ordenados por '
         'idade. A faixa cinza é a média ±1 DP do grupo saudável e a linha tracejada a média. '
         '<b>%d de %d grupos diagnósticos têm idade média abaixo da média dos saudáveis.</b> '
         'Passe o cursor sobre um ponto para ver n, idade e composição por sexo.</div>'
       % (abaixo, len(grandes)))

senilis = [k for k in grandes.index if 'senilis' in k.lower()]
extra = ''
if senilis:
    r = grandes.loc[senilis[0]]
    extra = ('<div class="kv"><b>Vox senilis</b> aparece como diagnóstico, com %d sessões e '
             'idade média de %.1f anos. É uma condição definida pelo envelhecimento da voz: '
             'nela a idade não é confundidor, é o próprio achado clínico. Vale uma frase no '
             'texto, e talvez uma análise sem esse grupo.</div>' % (int(r.n), r.idade))
sexo_extremo = grandes[(grandes.fem < 0.15) | (grandes.fem > 0.85)]
painel('O que isto responde',
       '<div class="kv">grupos diagnósticos com n &ge; %d: <b>%d</b>, cobrindo <b>%.0f%%</b> '
       'das sessões patológicas</div>'
       '<div class="kv">com idade média <b>abaixo</b> da dos saudáveis: <b>%d</b></div>'
       '<div class="kv">faixa das idades médias por diagnóstico: <b>%.1f a %.1f anos</b> '
       '(saudáveis: %.1f)</div>'
       '<div class="kv">sessões com mais de uma patologia listada: <b>%d (%.0f%%)</b></div>'
       '%s'
       '<div class="note" style="margin-top:14px">%s</div>'
       % (MIN_N, len(grandes), 100 * grandes.n.sum() / len(pa), abaixo,
          grandes.idade.min(), grandes.idade.max(), m_sa,
          int(mult.sum()), 100 * mult.mean(), extra,
          ('A diferença de idade <b>não vem de alguns diagnósticos</b>: ela está em '
           'praticamente todos. Isso descarta a leitura de que bastaria reponderar por '
           'diagnóstico, e indica que o desequilíbrio é do recrutamento — controles saudáveis '
           'jovens contra pacientes de clínica de todas as idades. Para o artigo, é um '
           'resultado mais forte que a tabela descritiva pedida.' if abaixo <= 2 else
           '<span class="alert">%d grupos diagnósticos têm idade média abaixo da dos '
           'saudáveis.</span> Parte do confundidor pode vir da composição diagnóstica, e uma '
           'análise reponderada por diagnóstico passa a ser necessária.' % abaixo)),
       abaixo > 2)

if len(sexo_extremo):
    linhas_sx = [[k, '%d' % int(r.n), '%.0f%%' % (100 * r.fem)] for k, r in sexo_extremo.iterrows()]
    painel('Diagnóstico e sexo',
           tabela(['Diagnóstico', 'Sessões', '% feminino'], linhas_sx)
           + '<div class="note">Diagnósticos com composição por sexo abaixo de 15% ou acima de '
             '85% de mulheres. Sexo sozinho não prediz o rótulo binário (AUC 0,499), porque os '
             'desequilíbrios se cancelam entre diagnósticos — mas prediz fortemente <i>qual</i> '
             'diagnóstico. Sexo não confunde a tarefa binária e confundiria qualquer análise '
             'por diagnóstico.</div>')

HTML.append('</div></body></html>')
rel = os.path.join(SAIDA, 'relatorio_bloco19.html')
open(rel, 'w', encoding='utf-8').write('\n'.join(HTML))

exp = grandes.reset_index().rename(columns={'pathologies': 'diagnosis', 'n': 'sessions',
                                            'falantes': 'speakers', 'idade': 'age_mean',
                                            'dp': 'age_sd', 'fem': 'prop_female'})
exp['age_diff_vs_healthy'] = exp.age_mean - m_sa
# sessions_base permite auditar o CSV sozinho: se for igual a sessions em vários
# grupos, os números são da base inteira e não do subcorpus.
exp['sessions_base'] = n_base.reindex(exp.diagnosis).fillna(0).astype(int).values
exp.to_csv(os.path.join(SAIDA, 'S1_diagnosticos.csv'), index=False, float_format='%.3f')
json.dump({'n_sessoes': int(len(S)), 'n_falantes': int(S.talkerid.nunique()),
           'saudaveis': {'n': int(len(sa)), 'idade': float(m_sa), 'dp': float(dp_sa)},
           'grupos': int(len(grandes)), 'cobertura': float(grandes.n.sum() / len(pa)),
           'abaixo_da_media_saudavel': int(abaixo),
           'multiplas_patologias': int(mult.sum()),
           'faixa_idade_media': [float(grandes.idade.min()), float(grandes.idade.max())]},
          open(os.path.join(SAIDA, 'S1_resumo.json'), 'w'), indent=1)
print('─' * 64)
print('grupos com n>=%d: %d, cobrindo %.0f%% das patológicas'
      % (MIN_N, len(grandes), 100 * grandes.n.sum() / len(pa)))
print('com idade média abaixo da dos saudáveis (%.1f): %d de %d' % (m_sa, abaixo, len(grandes)))
print('faixa das idades médias: %.1f a %.1f anos' % (grandes.idade.min(), grandes.idade.max()))
print('─' * 64)
print('relatório: %s' % rel)
print('CSV      : %s' % os.path.join(SAIDA, 'S1_diagnosticos.csv'))
print('✅ Bloco 19 completo')
