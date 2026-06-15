print("Programa iniciando!")

import sys
import numpy as np
from sklearn.tree import DecisionTreeClassifier, export_text

BASE = {
    "Yasuo": dict(homem=1, ranged=0, mago=0, assassino=0, lutador=1, suporte=0, engenharia=0, sombras=0, animal=0, mid=1, pirata=0),
    "Jinx": dict(homem=0, ranged=1, mago=0, assassino=0, lutador=0, suporte=0, engenharia=1, sombras=0, animal=0, mid=0, pirata=0),
    "Thresh": dict(homem=1, ranged=1, mago=0, assassino=0, lutador=0, suporte=1, engenharia=0, sombras=1, animal=0, mid=0, pirata=0),
    "Ahri": dict(homem=0, ranged=1, mago=1, assassino=0, lutador=0, suporte=0, engenharia=0, sombras=0, animal=1, mid=1, pirata=0),
    "Darius": dict(homem=1, ranged=0, mago=0, assassino=0, lutador=1, suporte=0, engenharia=0, sombras=0, animal=0, mid=0, pirata=0),
    "Lux": dict(homem=0, ranged=1, mago=1, assassino=0, lutador=0, suporte=1, engenharia=0, sombras=0, animal=0, mid=1, 
    pirata=0),
    "Zed": dict(homem=1, ranged=0, mago=0, assassino=1, lutador=0, suporte=0, engenharia=0, sombras=1, animal=0, mid=1, 
    pirata=0),
    "Warwick":dict(homem=1, ranged=0, mago=0, assassino=0, lutador=1, suporte=0, engenharia=0, sombras=0, animal=1, mid=0, pirata=0),
    "Ezreal": dict(homem=1, ranged=1, mago=0, assassino=0, lutador=0, suporte=0, engenharia=1, sombras=0, animal=0, mid=1, pirata=0),
    "Miss Fortune": dict(homem=0, ranged=1, mago=0, assassino=0, lutador=0, suporte=0, engenharia=1, sombras=0, animal=0, mid=0, pirata=1),
}

PERGUNTAS = {
    "homem":      "É um personagem masculino?",
    "ranged":     "Ataca à distância?",
    "mago":       "É um mago?",
    "assassino":  "É um assassino?",
    "lutador":    "É um lutador/bruiser?",
    "suporte":    "É suporte?",
    "engenharia": "Usa armas de fogo ou tecnologia?",
    "sombras":    "Tem tema sombrio / das sombras?",
    "animal":     "Tem aparência ou poderes de animal?",
    "mid":        "É jogado na rota mid?",
    "pirata":     "Tem temática de pirata?",
}

CAMPEOES  = list(BASE.keys())
ATRIBUTOS = list(PERGUNTAS.keys())


def entropia(prob):
    arr = np.array(list(prob.values()))
    arr = arr[arr > 1e-9]
    return float(-np.sum(arr * np.log2(arr)))

def melhor_pergunta(prob, restantes):
    H = entropia(prob)
    camps = list(prob.keys())
    arr   = np.array(list(prob.values()))
    best_q, best_g = None, -1.0
    for q in restantes:
        pq  = np.array([BASE[c][q] for c in camps])
        p_s = float(np.dot(arr, pq))
        p_n = 1.0 - p_s
        ps = arr * pq;       ps = ps / ps.sum() if p_s > 1e-9 else arr.copy()
        pn = arr * (1 - pq); pn = pn / pn.sum() if p_n > 1e-9 else arr.copy()
        hs = float(-np.sum(ps[ps>1e-9] * np.log2(ps[ps>1e-9])))
        hn = float(-np.sum(pn[pn>1e-9] * np.log2(pn[pn>1e-9])))
        g = H - (p_s * hs + p_n * hn)
        if g > best_g:
            best_g, best_q = g, q
    return best_q

def atualizar(prob, q, r):
    if r == "?":
        return dict(prob)
    novo, soma = {}, 0.0
    for c in prob:
        v = BASE[c][q] if r == "s" else (1 - BASE[c][q])
        novo[c] = prob[c] * v
        soma   += novo[c]
    if soma > 1e-9:
        for c in novo:
            novo[c] /= soma
    return novo

def perguntar(texto):
    print(f"\n  {texto}")
    while True:
        r = input("  > ").strip().lower()
        if r in ("s", "n", "?"):
            return r
        print("  Digite  s  (sim)  |  n  (não)  |  ?  (não sei)")


def parte_a():
    print("\n" + "═"*50)
    print("  PARTE A — Árvore de Decisão")
    print("═"*50)

    X = np.array([[BASE[c][a] for a in ATRIBUTOS] for c in CAMPEOES])
    y = np.array(CAMPEOES)
    arvore = DecisionTreeClassifier(criterion="entropy", random_state=42)
    arvore.fit(X, y)

    print("\nEstrutura (perguntas ordenadas por ganho de informação):\n")
    print(export_text(arvore, feature_names=ATRIBUTOS))
    print(f"Acurácia no treino: {arvore.score(X, y)*100:.0f}%\n")

    print("─"*50)
    print("  Agora vou fazer as perguntas da árvore.")
    print("  Responda:  s = sim  |  n = não\n")

    node  = 0
    feat  = arvore.tree_.feature
    thr   = arvore.tree_.threshold
    left  = arvore.tree_.children_left
    right = arvore.tree_.children_right

    while left[node] != -1:
        atrib = ATRIBUTOS[feat[node]]
        r = perguntar(PERGUNTAS[atrib])
        node = left[node] if (1 if r == "s" else 0) <= thr[node] else right[node]

    palpite = arvore.classes_[np.argmax(arvore.tree_.value[node])]
    print(f"\n  Árvore diz: {palpite.upper()}\n")


def parte_b():
    print("\n" + "═"*50)
    print("  PARTE B — Motor Bayesiano")
    print("═"*50)
    print(f"\n  Campeões: {', '.join(CAMPEOES)}")
    print("\n  Pense em um campeão e responda.")
    print("  s = sim  |  n = não  |  ? = não sei\n")

    prob      = {c: 1.0 / len(CAMPEOES) for c in CAMPEOES}
    restantes = list(ATRIBUTOS)
    historico = []
    rodada    = 0

    while restantes:
        top1 = max(prob, key=prob.get)
        if prob[top1] >= 0.88:
            break
        rodada += 1
        q = melhor_pergunta(prob, restantes)
        restantes.remove(q)

        top3 = sorted(prob.items(), key=lambda x: -x[1])[:3]
        print("  Candidatos: " + "  |  ".join(f"{c} {p*100:.0f}%" for c, p in top3))

        r = perguntar(PERGUNTAS[q])
        prob = atualizar(prob, q, r)
        historico.append((q, r))

    palpite   = max(prob, key=prob.get)
    confianca = prob[palpite]

    if confianca <= (1.0 / len(CAMPEOES)) + 0.01:
        print("\n" + "─"*50)
        print("  Não consegui obter informações suficientes para adivinhar.")
        print("  Tente responder mais perguntas com 'sim' ou 'não'.")
        print("─"*50)
        return

    print("\n" + "─"*50)
    print(f"  Você pensou em... {palpite.upper()}!")
    print(f"  Confiança: {confianca*100:.0f}%  |  Perguntas feitas: {rodada}")
    print(f"  Entropia: {np.log2(len(CAMPEOES)):.2f} bits → {entropia(prob):.2f} bits")
    print("─"*50)
    print("\n  Histórico:")
    for q, r in historico:
        s = "Sim" if r == "s" else ("Não" if r == "n" else "?")
        print(f"    {PERGUNTAS[q]}  →  {s}")
    print()


def menu():
    while True:
        print("\n" + "╔" + "═"*48 + "╗")
        print("║    AKINATOR — League of Legends                ║")
        print("╚" + "═"*48 + "╝")
        print(f"\n  {len(CAMPEOES)} campeões  ·  {len(ATRIBUTOS)} atributos\n")
        print("  1  Jogar  (Motor Bayesiano — Parte B)")
        print("  2  Jogar  (Árvore de Decisão — Parte A)")
        print("  3  Sair\n")

        op = input("  > ").strip()
        if op == "1":
            parte_b()
        elif op == "2":
            parte_a()
        elif op == "3":
            print("\n  Até mais!\n")
            break
        else:
            print("  Digite 1, 2 ou 3.")

if __name__ == "__main__":
    menu()