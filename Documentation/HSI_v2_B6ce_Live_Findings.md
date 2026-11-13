# B6ce — viabilitat de distribucions d'assignació: tots els grups certificats

2026-11-03 · Ariadna · [Readout científic](../../docs/HSI_v2_B6ce_Assignment_Distribution_Feasibility_Readout_20261103.md) · [Protocol](../../docs/prereg/HSI_v2_B6ce_Assignment_Distribution_Feasibility_v0.1.md) · [Paquet](../results/hsi_v2/assignment_distribution_feasibility/readout_20261103/package_index.json).

Viabilitat positiva per a les 1.741 firmes comunes comptades per bloc del banc B6bz. Els 76.291 parells físics impliquen 2.589 grups: 860/867/862 en B22/B23/B24. S'han reutilitzat 421 certificats de B6bz/B6cb/B6cc/B6cd i completat els 2.168 restants en quinze lots prefixats; tots passen. Productor per combinacions i checker per unions de tipus reconcilien cada parell i tota la cobertura.

El coll de capacitat era superar 150 grups i 4 MiB de context pendent per font en la ruta antiga. Cinc lots per font el resolen amb els mateixos límits per procés: màxim 150 grups, 4 MiB literal, 900 s, 4 GiB RSS mostrejada i 128 MiB d'eixida. El màxim literal observat per lot és 1.032.922 caràcters. Cost: 414,202 s en disset fases, 427,157 s de rellotge; pic 2.016,90 MiB. Un worker, cap retry o ampliació. 26.728 P locals, 27.296 consultes d'interval, 13.146.517 caràcters de context nou acumulat; cap P global o H.

610 proves en 48 mòduls passen; 24 noves. 192 identitats de codi, incloses les 189 predecessores intactes. Revisió interna i verificació computacional, cap PASS extern. Els certificats reutilitzats no són replays nous ni els parells són rèpliques independents. Hi ha sis blocs sense suport comú. Els ancoratges parcials diferents no acrediten independència genealògica.

Queda preparada la comparació per firma i bloc, amb material/context igualats i còpies explícites. **No s'han calculat freqüències d'orientació, associacions, residus o p-valors.** Recomanació pendent: distribucions completes per firma, resum amb igual pes per firma dins de bloc i sensibilitat al pes físic. No s'ha comprovat compatibilitat de cohorts globals ni representativitat de tota la font.

STOP després del readout. Next: Iban. Manuscrit intacte; B6ac continua obert.
