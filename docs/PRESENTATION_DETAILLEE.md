<div align="center">

# Fenrir v1.6

**Une intelligence artificielle qui a appris à jouer à Rocket League toute seule.**

Sans aucune démonstration humaine : elle est partie de zéro, en ne sachant même pas avancer vers la balle,
et a appris en jouant des milliards de fois contre elle-même.

![PPO](https://img.shields.io/badge/algorithme-PPO-1f6feb)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab)
![PyTorch](https://img.shields.io/badge/PyTorch-r%C3%A9seaux%20de%20neurones-ee4c2c)
![RLGym](https://img.shields.io/badge/RLGym-v2-6e40c9)
![RLBot](https://img.shields.io/badge/RLBot-v5-2ea043)

</div>

---

## En quelques chiffres

| | |
|---|---|
| **45 milliards** | de décisions prises à l'entraînement |
| **≈ 92 ans** | de jeu cumulé, vécus en quelques semaines grâce au simulateur |
| **32 paliers** | d'apprentissage, des bases jusqu'aux aériennes et aux démolitions |
| **15 décisions / s** | prises par le bot en match, comme un joueur qui réagit toutes les 67 ms |
| **17-0** | contre la meilleure IA intégrée au jeu (Psyonix All-Star) |
| **2-0** | contre Necto, bot de référence de la communauté, dans le vrai jeu |

---

## L'idée en une minute

Rocket League, c'est du football avec des voitures : on saute, on vole avec le boost, on frappe la balle
en l'air, on percute l'adversaire. C'est un jeu très difficile à programmer « à la main », parce qu'il
faut maîtriser une physique en trois dimensions en temps réel.

Plutôt que d'écrire les règles du jeu dans le code, on a utilisé l'**apprentissage par renforcement** :

1. le bot **essaie** des actions (accélérer, sauter, tourner, booster…) ;
2. il reçoit des **points** quand ce qu'il fait est bon (marquer, toucher la balle vers le but adverse,
   arrêter un tir) et en perd quand c'est mauvais (encaisser un but) ;
3. son réseau de neurones **s'ajuste** pour refaire plus souvent ce qui rapporte des points.

Répété des milliards de fois, ce processus fait émerger tout seul les gestes d'un vrai joueur : il apprend
à se placer, à tirer, à défendre, à disputer les kickoffs, à voler pour reprendre la balle en l'air.

Pour aller aussi vite, le bot ne s'entraîne pas dans le jeu lui-même mais dans **RocketSim**, une copie de
la physique de Rocket League sans graphismes, qui tourne des centaines de parties en parallèle et bien plus
vite que le temps réel. Une fois entraîné, il joue dans le **vrai jeu** grâce à **RLBot**.

---

## Comment il apprend

```mermaid
flowchart LR
    A["RocketSim<br/>des centaines de parties<br/>en parallèle"] -->|"ce que voit la voiture"| B["Réseau de neurones<br/>(le bot)"]
    B -->|"ses actions"| A
    A -->|"parties jouées<br/>+ points gagnés"| C["Apprentissage PPO<br/>(GPU / TPU)"]
    C -->|"bot amélioré"| B
    C -->|"versions figées"| D["Pool d'adversaires<br/>+ classement Elo"]
    D -->|"anciens bots<br/>comme sparring"| A
    B ==>|"meilleure version"| E["Vrai jeu<br/>via RLBot"]
```

- **Il joue contre lui-même** (self-play) : contre sa version actuelle, et contre ses anciennes versions,
  pour ne pas oublier comment battre des styles de jeu différents.
- **Il progresse par paliers**, comme un élève : on ne lui demande les aériennes qu'une fois qu'il sait
  frapper la balle correctement. Chaque palier ajoute ou renforce une seule compétence, pour savoir
  exactement ce qui a fait progresser (ou régresser) le bot.
- **Un classement Elo** compare toutes les versions entre elles, comme aux échecs : on sait ainsi si une
  nouvelle version est vraiment meilleure, et pas seulement différente.
- **Un garde-fou** surveille les récompenses : si le bot trouve une « astuce » pour gagner des points sans
  mieux jouer (par exemple toucher la balle en boucle sans jamais tirer), la récompense fautive est coupée
  automatiquement.

### Le parcours d'apprentissage

| Étape | Ce que le bot apprend |
|---|---|
| Bases | aller vite à la balle, la frapper fort, sauter et flipper sans crainte |
| Le jeu | marquer, défendre, gérer son boost |
| Précision et finition | cadrer ses tirs au lieu de frapper n'importe où, rendre les vols utiles |
| Lucidité | ne plus foncer sur toutes les balles : prendre un risque seulement s'il rapporte |
| Kickoffs, démolitions, aériennes | disputer chaque engagement, démolir l'adversaire, reprendre la balle en l'air |
| Duels aériens, arrêts, bumps | gagner les duels en l'air, arrêter les tirs, percuter l'adversaire |
| Petits pads, murs, double saut | ramasser le boost sur son chemin, jouer depuis les murs, sauter plus haut |
| Contacts, boost, tir cadré, mobilité | garder la balle, économiser le boost, rester toujours en mouvement |
| Sortir le défenseur | bumper ou démolir le dernier défenseur avant de marquer |

À chaque étape, on a regardé le bot jouer dans le vrai jeu, repéré ce qui lui manquait, et choisi la
compétence suivante en conséquence.

---

## Résultats

Version actuelle : **Fenrir v1.6 = v58055** (la 58 055ᵉ version du bot), depuis le 19/12/2026.

Fenrir v1.5 (v55975), état au 11/12/2026 : entraînée en plus contre Rain, elle a remplacé Fenrir v1.4 (v53610). En simulation, elle marque 41 % des buts contre Rain (Fenrir v1.4 : 27 %),
62 % contre Ripple (Fenrir v1.4 : 60 %) et 65 % contre Nexto (Fenrir v1.4 : 68 %). Dans le vrai jeu, le 11/12/2026,
elle bat Fenrir v1.4 5-2. Fenrir v1.4 avait battu Ripple à l'aller et au retour (13-8, 14-13) et Nexto 11-5.

### Dans le vrai jeu

Matchs de 5 minutes en 1 contre 1, chaque adversaire joué des deux côtés du terrain. Tournoi de Fenrir v1.1
(v45065) du 02/12/2026, 21 matchs : **16 victoires, 5 défaites, 203 buts à 71**.

| Adversaire | Résultat |
|---|---|
| **Fenrir v1** (v39795), version précédente | **6 victoires sur 6**, 29 buts à 14 |
| v37780, autre version récente | 5 victoires sur 5, 30 buts à 15 |
| IA_TD3, bot d'un autre groupe | 5 victoires sur 5, 119 buts à 1 |
| **Nexto**, successeur de Necto et l'un des meilleurs bots existants | 5 défaites : 6-7, 4-9, 8-9, 4-8, 3-8 |

Fenrir v1 avait déjà battu **Necto** (bot de référence de la communauté RLBot, 2 victoires sur 2 : 10-2, 12-4)
et **Psyonix All-Star**, la meilleure IA intégrée au jeu (jusqu'à **17-0**).

### En simulation

Sur 24 matchs contre chaque adversaire :

- **Necto** : 24 victoires sur 24 (266 buts à 33) ;
- **Nexto** : 14 victoires, 4 nuls, 6 défaites (59 % des buts ; Fenrir v1 : 12-4-8, 55 %).

Nexto reste à battre dans le vrai jeu : c'est le prochain objectif.

---

## Les vrais défis du projet

**Apprendre sans tricher.** Un bot qui apprend par récompenses cherche toujours le chemin le plus court
vers les points, même s'il n'a rien à voir avec bien jouer. Une partie importante du travail a consisté à
repérer ces dérives (un bot qui ralentit avant le kickoff pour arriver second, un autre qui touche la
balle en boucle) et à construire les récompenses pour qu'elles n'aient pas de faille.

**Passer du simulateur au vrai jeu.** Le jeu ne donne pas au bot exactement les mêmes informations que le
simulateur (par exemple depuis combien de temps la voiture a sauté). Le bot fait donc tourner, pendant le
match, une copie simulée de sa propre voiture pour recalculer ces informations comme à l'entraînement. On
a vérifié, image par image sur de vrais matchs, que le bot voit le jeu exactement comme pendant son
apprentissage.

**Entraîner à grande échelle.** Jusqu'à **165 000 décisions par seconde** sur les serveurs de Kaggle
(TPU, 224 cœurs pour la simulation), pilotés à distance depuis un ordinateur portable.

**Mesurer honnêtement.** Une nouvelle version n'est retenue que si elle bat les précédentes en
simulation, puis dans le vrai jeu. La dernière version entraînée (v41400) a ainsi été écartée : elle perd
5-0 contre v39795. À l'inverse, v45065 n'est devenue Fenrir v1.1 qu'après l'avoir battue 6-0 dans le vrai jeu, puis v47755
Fenrir v1.2 après avoir battu v45065 (2-0), v51250 Fenrir v1.3 après avoir dominé v47755 en simulation, v53610 Fenrir v1.4 après avoir battu Ripple 2-0 dans le vrai jeu, et v55975 Fenrir v1.5 après avoir battu v53610 5-2 dans le vrai jeu.

---

## Ce qu'il y a sous le capot

| | |
|---|---|
| Ce que voit le bot | la position, la vitesse et l'orientation de la balle et des voitures, le boost, les pads disponibles, et des prédictions de physique (où va la balle, qui l'atteindra en premier) |
| Son cerveau | un réseau de neurones de 3 couches de 512 neurones (~0,7 million de paramètres) |
| Ce qu'il décide | une action parmi 90 combinaisons de commandes, 15 fois par seconde |
| Algorithme | PPO (Proximal Policy Optimization), en self-play |
| Simulation | RocketSim + RLGym v2 |
| Calcul | PyTorch, sur processeur, GPU NVIDIA, iGPU Intel ou TPU Google |
| Vrai jeu | RLBot v5, uniquement hors ligne, jamais en partie classée |

---

## Ce qui n'a pas marché

Le bot actuel est le fruit d'une refonte complète. Avant elle, plusieurs pistes ont été essayées puis
abandonnées :

- **Copier des joueurs humains à partir de replays** : les replays ne contiennent pas les touches
  pressées, on ne peut donc pas savoir ce que le joueur a réellement fait.
- **Un seul cerveau qui pilote trois voitures** : le nombre de combinaisons d'actions explose ; chaque
  voiture est désormais pilotée séparément par le même réseau.
- **Imiter Nexto** : au lieu de le rattraper, le bot s'est dégradé ; l'idée a été abandonnée au profit
  de matchs d'entraînement contre plusieurs bots de référence.
- **Les premières versions (s1 à s9)** plafonnaient très tôt. La refonte (s10), repartie de zéro avec
  l'apprentissage par paliers et le classement Elo, a battu le meilleur ancien bot **38 victoires sur 40**
  dès sa première session.

---

## Remerciements

- [RLGym](https://rlgym.org) et [RocketSim](https://github.com/ZealanL/RocketSim), pour l'environnement
  et la simulation ;
- [RLBot](https://rlbot.org), pour l'accès au vrai jeu ;
- les auteurs de **Necto** et **Nexto**, adversaires de référence tout au long du projet.

<div align="center">

*Projet d'apprentissage par renforcement, ENSISA.*

</div>
