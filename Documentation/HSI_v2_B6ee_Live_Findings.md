# B6ee — Perfil Fibonacci i frontera derivats

2026-11-10. Resultat matemàtic condicional a la construcció amb P global.

La còpia exterior de la base i l'acumulació de totes les etapes de reducció
impliquen a_n(r)=F_[2(n−r)+2]. La recurrència diagonal és b_d=3b_(d−1)−b_(d−2),
amb b_0=1,b_1=3, i el quocient asimptòtic és φ² en aquest eix de multiplicitats.
No és ramificació binària ni dimensió fractal ni necessitat de la regla inicial.

Per a F_22 amb predecessor S_21, P té F_40,…,F_2 als rangs 1–20 i un embolcall
supervivent de rang 21. Aquest parell explica el residu +1 de la recurrència
al rang 19. Igualtats exactes amb el F0 retingut i el P guardat, amb un segon
descodificador/comparador; el constructor històric és compartit, no una
certificació independent del raw complet.

7 proves de desenvolupament; 40 snapshots i 320 passades literals reservades;
4 snapshots i 68 passades comprimits; cap discrepància. Reserva operacional
en aquesta etapa, no garantia d'absència d'exposició anterior.
Controls de còpia/acumulació canvien la recurrència; AND→XOR canvia 15/20
paraules de snapshot sense alterar el perfil. El cens no determina els bits.

Fonts canòniques (relatives a l'arrel del workspace):
- `docs/HSI_v2_B6ee_Profile_Derivation_20261110.md`: prova preparada.
- `docs/prereg/HSI_v2_B6ee_Profile_Derivation_v0.1.md`: criteris previs.
- `docs/HSI_v2_B6ee_Profile_Derivation_Readout_20261110.md`: resultat i límits.
- `docs/HSI_v2_B6ee_Internal_Audit_20261110.md` i `docs/HSI_v2_B6ee_Result_Validation_20261110.md`: revisió interna.
- `hsi_agents_project/results/hsi_v2/profile_derivation/B22_construction_reserved_20261110/`: prediccions, observacions, proves i manifest.

Cap extrapolació nova a B23/B24 híbrids. Bloc tancat per recapitulació;
la transferència de residus a H i un observable de contingut–context són
preguntes diferents, encara sense un nou experiment preparat.
