<div align="center">

<img src="assets/fenrir_banner.svg" alt="Fenrir" width="100%"/>

<br/>

![Version](https://img.shields.io/badge/version-Fenrir%20v1.3-ff7a1a)
![PPO](https://img.shields.io/badge/algorithme-PPO-1f8fff)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab)
![PyTorch](https://img.shields.io/badge/PyTorch-ee4c2c)
![RLGym](https://img.shields.io/badge/RLGym-v2-6e40c9)
![RLBot](https://img.shields.io/badge/RLBot-v5-2ea043)

**🐺 Un agent Rocket League entraîné par apprentissage par renforcement, parti de zéro. 🚗⚽**

</div>

---

## 👋 Bienvenue

**Fenrir** est un agent qui joue à Rocket League en 1 contre 1. Il est parti de **zéro** : au début, il
ne savait même pas avancer vers la balle. À force de jouer des milliards de parties contre lui-même, il a
appris tout seul à tirer, défendre, disputer les kickoffs, voler avec le boost et percuter l'adversaire.

> 🎓 ➜ ❤️ **D'un projet d'école à un projet perso**
>
> Fenrir est né comme un **petit projet scolaire** de mon parcours d'ingénieur en **IA / Machine
> Learning**. J'ai tellement adoré le construire et le voir progresser que j'ai continué bien au-delà du
> cours : c'est aujourd'hui un **projet perso qui me tient à cœur**.

---

## 🐺 Fenrir

<img src="assets/fenrir_logo.svg" alt="Logo Fenrir" width="180" align="right"/>

Dans la mythologie nordique, **Fenrir** est le loup géant, fils de **Loki**. Craint des dieux, il fut
enchaîné par **Gleipnir**, un lien forgé par les nains, qu'il brisera au **Ragnarök**.

<br clear="right"/>

---

## 🎬 En vidéo

<!-- Vidéos à ajouter ici -->

*Bientôt : des extraits de Fenrir en match dans le vrai jeu.* 🍿

---

## 🧠 Comment il apprend (version courte)

On n'a pas écrit les règles du jeu dans le code : on a utilisé l'**apprentissage par renforcement**.

| | |
|---|---|
| 🎮 **Il essaie** | accélérer, sauter, tourner, booster… 15 décisions par seconde |
| ⭐ **Il est noté** | des points quand c'est bien (marquer, arrêter un tir), des pénalités quand c'est mal (encaisser) |
| 🔁 **Il s'ajuste** | son réseau de neurones refait plus souvent ce qui rapporte des points |
| 🪞 **Il joue contre lui-même** | contre sa version actuelle et ses anciennes versions, pour ne rien oublier |
| 🪜 **Il progresse par paliers** | comme un élève : les bases d'abord, les aériennes et les démolitions ensuite |

Pour aller vite, il ne s'entraîne pas dans le jeu mais dans **RocketSim**, une copie de la physique de
Rocket League sans graphismes, qui fait tourner des centaines de parties en parallèle. Une fois entraîné,
il joue dans le **vrai jeu** grâce à **RLBot**.

---

## 🏆 Résultats

| Adversaire | |
|---|---|
| 🦾 **Necto**, meilleur bot de 2022 | ✅ battu largement : **100 % de victoires** |
| 👑 **Nexto**, niveau top 0,2 % des joueurs | ✅ battu |

---

## 🛠️ Les outils

- 🐍 **Python** et 🔥 **PyTorch** pour le réseau de neurones
- 🏎️ **RocketSim** + **RLGym v2** pour la simulation
- 📈 **PPO** (Proximal Policy Optimization) en self-play, avec un classement **Elo** entre les versions
- ☁️ **Kaggle** (GPU / TPU) pour les longs entraînements
- 🎮 **RLBot v5** pour jouer dans le vrai jeu

Envie de plus de détails (parcours d'apprentissage, résultats complets, ce qui n'a pas marché) ?
👉 [Présentation détaillée](docs/PRESENTATION_DETAILLEE.md)

---

## ⚖️ Fair-play

Fenrir joue **uniquement hors ligne**, via RLBot. Il n'est **jamais** utilisé en ligne ni en partie
classée : un bot n'a rien à faire face à de vrais joueurs qui ne l'ont pas choisi. 🤝

## 🙏 Merci

- [RLGym](https://rlgym.org) et [RocketSim](https://github.com/ZealanL/RocketSim) pour l'environnement et la simulation
- [RLBot](https://rlbot.org) pour l'accès au vrai jeu
- les auteurs de **Necto** et **Nexto**, adversaires (et modèles) tout au long du projet

<div align="center">

<br/>

*Projet né à l'ENSISA, devenu une passion.* 🐺🔥

</div>
