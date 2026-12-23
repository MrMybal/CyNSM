<table width="100%">
  <tr>
    <td width="300" align="left" valign="top">
      <a href="docs/TechnicalReference.md">Référence technique (EN)</a><br>
      <a href="https://github.com/MrMybal/CyNSM">Dépôt GitHub</a><br><br>
      <sub>README</sub><br>
      <a href="README.md">English</a> · <a href="README.fr.md">Français</a>
    </td>
    <td width="400" align="center" valign="middle">
      <strong>Cy Neural Shadow Map</strong><br>
      <sub>C++20 · CPU · Vulkan 1.3 · Slang</sub>
    </td>
    <td width="300" align="right" valign="top">
      <p><sub>Licence de la bibliothèque</sub><br><a href="LICENSE"><strong>MIT</strong></a></p>
      <p><sub>Version</sub><br><a href="VERSION.fr.md"><strong>0.1.0</strong></a><br><strong>À compiler</strong></p>
    </td>
  </tr>
</table>

<h1 align="center">CyNSM</h1>

**CyNSM** reconstruit des ombres douces à partir des cartes de profondeur et des données de surface déjà produites par le moteur de rendu. La bibliothèque gère les ombres directionnelles en cascades et les projecteurs, avec une implémentation de référence sur CPU et un traitement Vulkan.

> **0.1.0** · Entraînez un modèle hors ligne ou commencez par l’un des filtres analytiques intégrés. Consultez les [notes de version et limites](VERSION.fr.md) et le [suivi des problèmes](https://github.com/MrMybal/CyNSM/issues).

| Carte d’ombres sans filtrage | Reconstruction neuronale de la même vue |
|:---:|:---:|
| [![Carte d’ombres sans filtrage](assets/screenshots/hard_sm.png)](assets/screenshots/hard_sm.png) | [![Reconstruction neuronale de la même vue](assets/screenshots/cynsm_neural.png)](assets/screenshots/cynsm_neural.png) |

## Comment une ombre est reconstruite

Une pyramide à cinq niveaux résume les profondeurs des texels voisins. Pour chaque pixel, le réseau reçoit 32 caractéristiques, dont les écarts de profondeur, l’orientation de la surface et une estimation de la largeur de la pénombre. Il prédit la visibilité ou combine sa prédiction avec un filtre spatial.

- **Visibilité directe.** `OutputMode::DirectVisibility` produit une valeur qui va de l’ombre complète à la pleine lumière.
- **Filtrage hybride.** `OutputMode::HybridFilter` combine une prédiction avec la pénombre locale et les informations de contact.
- **Comparaison.** Appliquez une ombre dure, PCF16 ou PCSS aux mêmes données. La session Vulkan peut exploiter les vecteurs de mouvement pour stabiliser le résultat dans le temps.

---

## Installation

Compilez les sources avec un compilateur C++20, CMake 3.23 ou plus récent et Ninja. Sous Windows, utilisez un terminal développeur Visual Studio x64. La version CPU fonctionne sans GPU, Vulkan ni Slang.

Placez [CyNNL 0.4.2](https://github.com/MrMybal/CyNNL) dans un dossier voisin. La version minimale acceptée est CyNNL 0.4.0.

## Sources, compilation et bibliothèques nécessaires

### Compiler et tester sur CPU

Partez d’un dossier vide. Si vous avez déjà CyNNL, ignorez la première commande et indiquez son dossier dans `CYNNL_DIR`.

```sh
git clone https://github.com/MrMybal/CyNNL.git
git clone https://github.com/MrMybal/CyNSM.git
cd CyNSM
cmake -S . -B build/cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DCYNNL_DIR=../CyNNL -DCYNSM_ENABLE_VULKAN=OFF
cmake --build build/cpu
ctest --test-dir build/cpu --output-on-failure
```

### Entraîner un premier modèle d’ombres

```sh
./build/cpu/cynsm-train --backend cpu --preset tiny --steps 4 --views 2 --res 32 --spp 4 --out build/cpu/shadow.cynsm
```

L’outil crée deux petites vues, effectue quatre itérations et enregistre `build/cpu/shadow.cynsm`. Cet essai vérifie l’entraînement et l’écriture du fichier. Augmentez le nombre de vues, d’échantillons et d’itérations pour obtenir un filtre exploitable.

### Intégrer la bibliothèque au moteur

Liez `cynsm::core` pour l’évaluation CPU, `cynsm::train` pour l’entraînement ou `cynsm::vk` pour l’évaluation GPU. Réglez `LightDesc::unitsPerMeter` sur `100` si les positions et les profondeurs sont en centimètres. La valeur par défaut est `1` pour les mètres.

<details>
<summary><strong>Compiler la version Vulkan facultative</strong></summary>

Utilisez un périphérique et un pilote Vulkan 1.3 ou ultérieur offrant les fonctions nécessaires au mode choisi. Ajoutez `slangc` au `PATH` ou indiquez son exécutable dans `CYNNL_SLANGC_PATH`. Les commandes ci-dessous désactivent le téléchargement automatique du compilateur.

```sh
cmake -S . -B build/vk -G Ninja -DCMAKE_BUILD_TYPE=Release -DCYNNL_DIR=../CyNNL -DCYNSM_ENABLE_VULKAN=ON -DCYNNL_FETCH_SLANG=OFF
cmake --build build/vk
ctest --test-dir build/vk --output-on-failure
```

La bibliothèque intègre le SPIR-V par défaut. Utilisez `-DCYNSM_EMBED_SPIRV=OFF` pour charger les fichiers de shaders à l’exécution.

</details>

---

## Licence

CyNSM est distribué sous [licence MIT](LICENSE). Conservez les mentions de copyright et d’autorisation lors de la redistribution du code.

### Bibliothèques et outils

| Composant · source | Licence · texte | Rôle et périmètre |
|---|---|---|
| [CyNNL 0.4.2](https://github.com/MrMybal/CyNNL) | [MIT](https://github.com/MrMybal/CyNNL/blob/main/LICENSE) | Exécution des réseaux sur CPU et, en option, sur Vulkan. |
| [Vulkan-Headers 1.4.350](https://github.com/MrMybal/CyNNL/tree/main/third_party/vulkan-headers) | [Apache-2.0 OU MIT](https://github.com/MrMybal/CyNNL/blob/main/third_party/vulkan-headers/LICENSE.md) | Déclarations Vulkan pour la compilation GPU. |
| [volk 1.4.350](https://github.com/MrMybal/CyNNL/tree/main/third_party/volk) | [MIT](https://github.com/MrMybal/CyNNL/blob/main/third_party/volk/LICENSE.md) | Chargement des fonctions Vulkan pour le GPU. |
| [doctest 2.4.11](https://github.com/MrMybal/CyNNL/tree/main/third_party/doctest) | [MIT](https://github.com/MrMybal/CyNNL/blob/main/third_party/doctest/LICENSE.txt) | Suites de tests uniquement. |
| [Slang 2026.23.1](https://github.com/shader-slang/slang/tree/v2026.23.1) | [Apache-2.0 WITH LLVM-exception](https://github.com/shader-slang/slang/blob/v2026.23.1/LICENSE) | Compile les shaders GPU en SPIR-V pendant la construction. |

## Références et liens

- [Référence technique, exemples et mesures (EN)](docs/TechnicalReference.md)
- [Caractéristiques des ombres](include/cynsm/core/features.hpp)
- [API d’entraînement](include/cynsm/train/trainer.hpp)
- [Session Vulkan](include/cynsm/vk/vk_session.hpp)
- [Module Slang public](shaders/public/cynsm.slang)
- [Notices des dépendances de CyNNL](https://github.com/MrMybal/CyNNL/blob/main/third_party/README.md)
- [Notes de version](VERSION.fr.md)
- [Dépôt GitHub](https://github.com/MrMybal/CyNSM)
- [Issues](https://github.com/MrMybal/CyNSM/issues)
