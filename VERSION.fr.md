# CyNSM 0.1.0

[English](VERSION.md) · [Français](VERSION.fr.md) · [README](README.fr.md) · [MIT](LICENSE)

Le [projet CMake](CMakeLists.txt) déclare la version **0.1.0**. Ces notes décrivent les sources actuelles.

## Évolutions depuis la première implémentation

- Les paramètres de lumière suivent l’image et la passe enregistrées. `unitsPerMeter` permet de travailler en centimètres ou dans une autre unité du moteur.
- Le filtrage reste dans la tuile de la cascade. Si un point sort de la projection courante, l’échantillonnage peut continuer dans la cascade suivante.
- La pyramide de profondeur conserve les obstacles en bordure des cartes de taille impaire. Les projecteurs respectent le cône extérieur.
- Le traitement par lots réserve ses tampons à la demande. Les vecteurs coopératifs prennent en charge les réseaux de 64 ou 128 unités cachées.

## Limites d’intégration

Le moteur doit fournir des données cohérentes de profondeur, de lumière et de surface. Réglez l’échelle de la scène avant l’extraction des caractéristiques. La stabilisation temporelle demande des vecteurs de mouvement adaptés. Les accélérations GPU dépendent des fonctions activées sur le périphérique.

Consultez les exemples de la [référence technique en anglais](docs/TechnicalReference.md) et le [suivi des problèmes](https://github.com/MrMybal/CyNSM/issues) pour les signalements en cours.
