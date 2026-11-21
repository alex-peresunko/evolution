import math

# --- Display / World ---
SCREEN_WIDTH = 1400
SCREEN_HEIGHT = 900
WORLD_WIDTH = 6000
WORLD_HEIGHT = 4000
MINIMAP_WIDTH = 200
MINIMAP_HEIGHT = int(WORLD_HEIGHT / WORLD_WIDTH * MINIMAP_WIDTH)
MINIMAP_X, MINIMAP_Y = 10, 10
ZOOM_MAX = 4.0               # mouse wheel zoom in game.py; the minimum fits the world
ZOOM_STEP = 1.15             # zoom factor per wheel notch

# --- Population ---
NUM_HERBIVOROUS = 120
NUM_CARNIVORES = 30
NUM_FOOD = 1600
NUM_OBSTACLES = 5
NUM_TREES = 14
TREE_CROWN_RADIUS_RANGE = (34, 60)  # px; dinosaurs are ~25-45 px long
TREE_TRUNK_FRACTION = 0.28          # solid trunk side as a share of the crown radius
TREE_CROWN_ALPHA = 215              # crowns are drawn over creatures
FOOD_RADIUS = 3
FOOD_RESPAWN_RATE = 4           # items per tick

# --- Spatial Grid ---
GRID_CELL_SIZE = 200

# --- Gene-drift chart (G in game.py): species mean of each gene / its default ---
GENE_CHART_COLORS = {
    "size": (120, 200, 255), "max_speed": (255, 210, 80), "sight_distance": (160, 255, 140),
    "sight_angle": (80, 220, 200), "max_stamina": (255, 150, 90), "attractiveness": (255, 120, 200),
    "mutation_rate": (200, 160, 255), "lifespan": (230, 230, 230), "litter_size": (255, 90, 90),
    "mate_instinct": (255, 255, 120),
}

# --- Score / Worker sync ---
SCORE_SAMPLE_INTERVAL = 200
CHART_HISTORY_SAVE_MAX = 500  # chart samples per series kept in a saved brain file
WORKER_SYNC_INTERVAL = 300       # ticks between island brain exchanges (background mode)
WATCH_POLL_SECONDS = 1.0         # how often watch mode (game.py --watch) checks brain files
ISLAND_IMMIGRANTS = 4            # weakest creatures replaced by an imported better brain

# --- Gene Defaults ---
# Shared by both species: brain mutation of the offspring, aging, litter size, a neutral
# colour marker (drawn as a hue shift, used for speciation) and mate_instinct, the share of a
# ready adult's steering that turns it toward the nearest mate whatever its brain says.
_LIFE_HISTORY_GENES = {
    "mutation_rate": 0.08, "mutation_amount": 0.15,
    "lifespan": 3000, "litter_size": 1.0, "color": 0.5,
    "mate_instinct": 0.75,
}
DEFAULT_HERBIVORE_GENES = {
    "size": 16, "max_speed": 5, "sight_distance": 150,
    "sight_angle": math.radians(180), "max_stamina": 1000, "attractiveness": 10,
    **_LIFE_HISTORY_GENES,
}
DEFAULT_CARNIVORE_GENES = {
    "size": 8, "max_speed": 10, "sight_distance": 600,
    "sight_angle": math.radians(120), "max_stamina": 1200, "attractiveness": 10,
    **_LIFE_HISTORY_GENES,
}

# --- Gene Constraints ---
GENE_MIN_MAX = {
    "size": (5, 25),
    "max_speed": (2, 10),
    "sight_distance": (50, 800),
    "sight_angle": (math.radians(10), math.radians(360)),
    "max_stamina": (500, 2500),
    "attractiveness": (1, 100),
    "mutation_rate": (0.005, 0.4),
    "mutation_amount": (0.02, 0.6),
    "lifespan": (1000, 20000),
    "litter_size": (1, 4),
    "color": (0, 1),
    "mate_instinct": (0, 1),
}
# Size ranges don't overlap: herbivores are always the bigger species. GENE_MIN_MAX["size"][1]
# normalises the size input and contact reach, so it must stay the largest size.
HERBIVORE_GENE_MIN_MAX = {**GENE_MIN_MAX, "size": (12, 25)}
CARNIVORE_GENE_MIN_MAX = {**GENE_MIN_MAX, "size": (5, 10), "max_speed": (2, 15)}

# --- Food ---
FOOD_MAX_LIFETIME = 1500
FOOD_MIN_HEALTH_FACTOR = 0.2

# --- Creature ---
HERBIVORE_HEALTH = 5000
CARNIVORE_HEALTH = 5000
HERBIVORE_HEALTH_PER_FOOD = 600
CARNIVORE_HEALTH_PER_FOOD = 1200
CREATURE_ROTATION_SPEED = 0.25
TURN_RESPONSE = 0.2             # share of the gap to the commanded turn rate closed each tick
HEALTH_LOST_ON_HIT = 50
# Solid bodies: after acting, creatures are pushed out of each other and out of carcasses.
BODY_RADIUS_FACTOR = 0.9        # body radius = size * factor (< 1: bodies may overlap a little); 0 turns collisions off
COLLISION_PASSES = 2
CONTACT_REACH = 2.0             # bodies this close count as touching (bites, scavenging)
RESTITUTION = 0.3               # collision bounce: 0 bodies stop dead, 1 billiard balls
KNOCK_FRICTION = 0.6            # share of the knockback velocity kept each tick
KNOCK_MIN = 0.05                # px/tick: smaller knockback stops
IMPACT_DAMAGE_THRESHOLD = 4.0   # px/tick of velocity change from collisions in one tick
IMPACT_DAMAGE = 50              # health per px/tick of velocity change above the threshold
TOUCH_TOLERANCE = 4.0           # px: touch is felt from this gap; 0.5 at contact, 1 when this deep
CARNIVORE_BITE_ANGLE = math.radians(60)
HUNGER_MAX = 400
HUNGER_HEALTH_PENALTY = 5
REPRODUCTION_HEALTH_THRESHOLD = 0.5
MAX_REPRODUCTIONS = 50
HEALTH_LOSS_PER_TICK = 1
HEALTH_SPEED_FLOOR = 0.5        # share of its speed a creature keeps at zero health
HEALTH_LOSS_SPEED_FACTOR = 0.1
# Upkeep: HEALTH_LOSS_PER_TICK times a weighted sum of trait / species-default ratios. The
# weights sum to 1, so a creature with default genes pays exactly HEALTH_LOSS_PER_TICK.
UPKEEP_WEIGHTS = {
    "body": 0.5,            # (lean size / default size) ** KLEIBER_EXPONENT
    "sight": 0.25,          # sight_distance * sight_angle
    "stamina": 0.1,
    "lifespan": 0.1,        # somatic maintenance
    "attractiveness": 0.05,  # costly display (handicap)
}
KLEIBER_EXPONENT = 0.75
REPRODUCTION_COOLDOWN_TICKS = 180   # 3 s at 60 TPS
# Food limits the populations; this cap (x start count) only bounds the cost of a tick.
REPRODUCTION_POP_CAP_FACTOR = 4
MATE_SELECTION_RADIUS = 60
MATE_ATTRACTION_RADIUS = 500
MATE_SEEK_HUNGER_THRESHOLD = 0.5
MATE_SEEK_DANGER_THRESHOLD = 0.35
MATE_SEEK_MIN_SPEED = 0.53      # times the mate_instinct gene: the least effort while seeking
MATE_REFUSE_THRESHOLD = -0.5    # mate output below which a creature neither breeds nor seeks
SMELL_DISTANCE = 400
MAX_NORMALIZED_SIGHT_DISTANCE = 2000
HEALTH_GAIN_SIZE_PENALTY = 0.01

# --- Trait Dependency Factors ---
SIZE_SPEED_PENALTY_FACTOR = 0.08
SPEED_STAMINA_EXPONENT = 1.2
SIZE_STAMINA_FACTOR = 80

# --- Life Stage ---
ADULTHOOD_AGE = 200
SENESCENCE_RATE = 3             # extra health loss per tick at twice the lifespan gene, linear
PARENTAL_INVESTMENT = 0.3       # share of its health each parent gives; the litter splits the sum
LITTER_SPREAD = 6               # px; littermates are placed around the parents' midpoint
JUVENILE_SIZE_FACTOR = 0.2

# --- Stamina ---
STAMINA_EFFORT_THRESHOLD = 0.6  # brain speed output above which running costs stamina
STAMINA_DEPLETION_RATE = 3.0    # per tick at full effort
STAMINA_REGEN_RATE = 1.0
STAMINA_EXHAUSTION_PENALTY = 0.2
STAMINA_RECOVERY_SHARE = 0.2    # a winded creature runs again at this share of max stamina

# --- Lakes (swimmable: slow and tiring) ---
NUM_LAKES = 8
LAKE_RADIUS_RANGE = (80, 200)          # mean shore radius
LAKE_LOBES = (1, 4)                    # overlapping blobs merged into one lake
LAKE_SHORE_ROUGHNESS = 0.45            # blob shore radius varies within (1 +- this) * mean
LAKE_SHORE_HARMONICS = 10              # bays and headlands per blob, coarse to fine
WATER_SPEED_FACTOR = 0.35
# Thirst: ticks since the last drink. A creature drinks while its body reaches a lake.
THIRST_MAX = 1800               # past this, dehydration costs health
THIRST_HEALTH_PENALTY = 1       # per tick at 2 x THIRST_MAX and beyond, linear from THIRST_MAX
DRINK_RATE = 60                 # thirst quenched per tick at the water
WATER_SENSE_RADIUS = 1500       # px to the nearest shore at which a creature knows the way
HERBIVORE_SWIM_STAMINA_COST = 3.0   # per tick in water, replaces regen
CARNIVORE_SWIM_STAMINA_COST = 8.0

# --- Chases & fights ---
BITE_DAMAGE = 1800              # vs. 5000 health: ~3 bites kill a healthy adult
BITE_COOLDOWN_TICKS = 25
BITE_HEALTH_TRANSFER = 0.25     # share of the damage the carnivore gains as health
BITE_SCORE = 0.25               # per bite landed; a kill adds 1
ADRENALINE_STAMINA = 300        # stamina a bitten herbivore gains, so it can escape
HURT_FADE_TICKS = 30            # the hurt input falls from 1 to 0 this many ticks after a bite
RETALIATION_DAMAGE = 600        # times (prey.size / carn.size - 1), capped at 3x; split
                                # between the carnivores touching the prey
# Herd defence: a bite misses with chance CONFUSION_MAX_MISS * min(1, herd / CONFUSION_HERD_NORM),
# herd = other herbivores within CONFUSION_RADIUS of the prey. 0 disables it.
CONFUSION_RADIUS = 120
CONFUSION_HERD_NORM = 6
CONFUSION_MAX_MISS = 0.6
# Pack hunting: a bite on prey another carnivore bit within PACK_WINDOW_TICKS does
# PACK_BITE_BONUS x damage, and a kill gives those other biters PACK_ASSIST_SCORE.
PACK_WINDOW_TICKS = 60
PACK_BITE_BONUS = 1.3
PACK_ASSIST_SCORE = 0.5
# Trampling: an adult herbivore running head-on into a carnivore (within TRAMPLE_ANGLE, at
# TRAMPLE_MIN_SPEED or more) does TRAMPLE_DAMAGE x clamp(size ratio, 1, TRAMPLE_MAX_SIZE_RATIO)
# x min(TRAMPLE_MAX_SPEED_RATIO, speed / TRAMPLE_REF_SPEED) x herd courage x mob bonus, and
# stuns it (no bites) for TRAMPLE_STUN_TICKS.
TRAMPLE_DAMAGE = 600
TRAMPLE_MIN_SPEED = 3.0         # px/tick
TRAMPLE_REF_SPEED = 5.0
TRAMPLE_MAX_SPEED_RATIO = 1.5
TRAMPLE_MAX_SIZE_RATIO = 3.0
TRAMPLE_ANGLE = math.radians(60)
TRAMPLE_COOLDOWN_TICKS = 30
TRAMPLE_STUN_TICKS = 20
TRAMPLE_SCORE = 0.25            # per trample; a kill adds 1
HERD_COURAGE_MAX = 0.5          # x(1 + this * min(1, herd / CONFUSION_HERD_NORM)), herd as for confusion
# Mobbing: a trample on a carnivore another herbivore trampled within MOB_WINDOW_TICKS does
# MOB_BONUS x damage, and a kill gives those other tramplers MOB_ASSIST_SCORE.
MOB_WINDOW_TICKS = 60
MOB_BONUS = 1.3
MOB_ASSIST_SCORE = 0.5

# Stealth: the other species sees and smells a creature standing still from this share of the
# usual range, growing linearly to the whole range at its top speed. 1 turns stealth off.
STILL_SIGHT_RANGE = 0.7
STILL_SMELL_RANGE = 0.5

# --- Carcasses ---
CARCASS_MEAT_PER_SIZE = 120
CARCASS_LIFETIME = 1200
CARCASS_FRESH_TICKS = 300       # then the meat rots away evenly, down to bones at the lifetime
CARCASS_EAT_RATE = 40           # meat eaten per tick of contact
SCAVENGE_SCORE_FACTOR = 0.5

# --- Meals (creatures stand still while eating; 0 = instant eating on the move) ---
HERBIVORE_EAT_TICKS = 45        # food's health is absorbed gradually over the meal
CARNIVORE_EAT_TICKS = 60        # ticks spent at a carcass, eating CARCASS_EAT_RATE per tick
MEAL_BREAK_THRESHOLD = 0.5      # stop_eating output above which a meal is abandoned, rest lost

# --- Weight (food eaten at full health is stored as fat) ---
FAT_MAX = 3000                  # fat cap, in health units
FAT_STORE_EFFICIENCY = 0.5      # fat gained per unit of surplus health
FAT_BURN_PER_TICK = 0.5         # basal metabolism
FAT_SPEED_PENALTY = 0.6         # speed / (1 + 0.6 * fat/FAT_MAX): full fat = 62% speed
FAT_SIZE_FACTOR = 0.4           # body size * (1 + 0.4 * fat/FAT_MAX)

# --- Kin sense / signals ---
KIN_SENSE_RADIUS = 250
KIN_DENSITY_NORM = 8
NUM_SIGNALS = 3                 # call channels; a creature hears the loudest kin on each
SIGNAL_RADIUS = 300             # also how far the other species overhears a call
SIGNAL_HEALTH_COST = 0.5        # per tick for each channel at full loudness

# --- Scent marks (each species' decaying trails on a grid, smelled through three antennae) ---
SCENT_CELL_SIZE = 40            # px
SCENT_DECAY = 0.995             # share of a mark left after a tick: half gone in ~140 ticks
SCENT_TRAIL = 1.0               # left per tick by every creature
SCENT_MARK = 4.0                # extra per tick at a full `mark` output
SCENT_ANTENNA_REACH = 60        # px from the body centre to each sample point
SCENT_ANTENNA_ANGLE = math.radians(45)   # side antennae, either side of the heading
SCENT_NORM = 10.0               # marks at which the strength input reads tanh(1) = 0.76

# --- Food patches ---
FOOD_PATCH_COUNT = 3
FOOD_PATCH_SHARE = 0.8          # share of the food that didn't regrow, placed in a patch
FOOD_PATCH_RADIUS = 110         # Gaussian sigma
FOOD_PATCH_SPEED = 0.3
FOOD_PATCH_TURN = 0.05

# --- Regrowth ---
FOOD_REGROW_SHARE = 0.3         # share of respawned food that sprouts beside existing food
FOOD_REGROW_RADIUS = 120        # Gaussian sigma around the parent item
FOOD_REGROW_CROWD_RADIUS = 40
FOOD_REGROW_CROWD = 3           # this many items within the crowd radius: no sprout there

# --- Day/night ---
DAY_LENGTH_TICKS = 3600
NIGHT_SIGHT_FACTOR = 0.35       # share of sight distance left at midnight

# --- Seasons ---
SEASONS_ENABLED = False         # off: endless midsummer
SEASON_LENGTH_TICKS = 2 * DAY_LENGTH_TICKS   # one year; a run starts in spring
SEASON_FOOD_AMPLITUDE = 0.65    # food cap x (1 + 0.65 * season): summer 1.65x, winter 0.35x
WINTER_COLD_COST = 0.3          # extra health loss per tick at midwinter, lean
WINTER_FAT_INSULATION = 0.8     # share of the cold cost that full fat stores take away

# --- Neural Network ---
NUM_WHISKERS = 3
NUM_MEMORY = 6
WHISKER_TARGET_WIDTH = 12   # px; a target this close to a whisker ray is hit by it
BRAIN_INPUTS = (
    NUM_WHISKERS  # obstacle proximity
    + 2 + 2 + 2   # target, smell, prey velocity
    + 3 + 6       # health, sin/cos angle, normalized genes/stamina/hunger
    + 3 + 2       # kin angle/dist/density, signal angle/strength
    + 2 + 1       # carcass angle/dist, light
    + NUM_MEMORY
    + NUM_WHISKERS  # target whiskers (food / prey along each ray)
    + 1             # season
    + 2             # carcass smell angle/strength
    + 1             # in water
    + 1             # eating
    + 1             # hurt
    + 4             # touch by kin / the other species: strength, angle
    + 3             # nearest fertile kin angle/dist, own fertility
    + 3             # thirst, nearest water angle/dist
    + 4             # scent marks of the own / the other species: strength, bearing
    + 2 * (NUM_SIGNALS - 1)   # kin calls on the channels after the first: angle, strength
    + 2             # the other species' loudest call: angle, strength
)
# rotation, speed, signal, memory, stop eating, mate, mark, calls on the other channels
BRAIN_OUTPUTS = 6 + NUM_MEMORY + NUM_SIGNALS - 1
BRAIN_TOPOLOGY = [BRAIN_INPUTS, 24, 12, BRAIN_OUTPUTS]

# --- Evolution ---
MUTATION_RATE = 0.08
MUTATION_AMOUNT = 0.15
GENE_MUTATION_AMOUNT = 0.10      # multiplicative, +-10% of the gene
ADDITIVE_GENE_MUTATION = {"color": 0.03, "mate_instinct": 0.03}  # genes mutated by +-amount instead
# Speciation: mates must be within this RMS gene distance (each gene / its species' range).
SPECIATION_DISTANCE = 0.12
SURVIVAL_RATE = 0.15
# Every ELITE_REINJECT_INTERVAL ticks the lowest-scoring ELITE_REINJECT_COUNT creatures of each
# species are replaced by the Hall of Fame brain and mutated copies (0 disables).
ELITE_REINJECT_INTERVAL = 0
ELITE_REINJECT_COUNT = 2
# Mate choice: Creature.display() / default attractiveness plus this weight times score / best
# candidate's score.
MATE_SCORE_WEIGHT = 0.0
HOF_SCORE_HALF_LIFE = 10000      # ticks; Hall of Fame and elite scores fade so newer brains win
ELITE_POOL_SIZE = 10             # best recently retired brains per species, bred after extinction
REPOPULATE_RANDOM_SHARE = 0.2    # share of an extinct species respawned with random brains
AUTOSAVE_INTERVAL = 100
BRAIN_HISTORY_KEEP = 10           # snapshots of earlier best brains kept in saved_brains/history
RESPAWN_IMMUNITY_TICKS = 500

# --- Colors (pygame only) ---
COLOR_CREATURE = (0, 255, 0)
COLOR_CARNIVORE = (255, 120, 120)
COLOR_BEST_CREATURE = (255, 255, 0)
COLOR_OBSTACLE = (60, 60, 60)
COLOR_TREE = (46, 110, 52)
COLOR_WHISKER = (0, 125, 0)
COLOR_CARNIVORE_WHISKER = (125, 0, 0)
COLOR_TARGET_WHISKER = (255, 220, 60)
COLOR_TEXT = (255, 255, 255)
COLOR_BIRTH = (0, 255, 255)
CHART_FONT_SIZE = 15         # at chart scale 1.0
CHART_SIZE = (150, 75)       # at chart scale 1.0
CHART_SCALE_DEFAULT = 2.0    # , / . in game.py zoom the charts
CHART_SCALE_MIN, CHART_SCALE_MAX, CHART_SCALE_STEP = 1.0, 3.0, 0.25
# [ / ] in game.py raise and lower the opacity in HUD_ALPHA_STEPS equal steps between
# HUD_ALPHA_MIN and 255 (solid).
HUD_ALPHA_MIN, HUD_ALPHA_STEPS = 15, 20
HUD_ALPHA = 63               # starting opacity of every HUD panel and chart (background, text, lines),
                             # 0 (clear) .. 255 (solid)
HUD_FONT_SIZE = 18

# --- Brain panel (game.py, N toggles) ---
BRAIN_VIEW_EDGE_FRACTION = 0.15  # strongest share of connections drawn
BRAIN_VIEW_HISTORY = 200         # ticks of output history in the sparklines
BRAIN_PANEL_SIZE = (430, 520)
COLOR_BRAIN_NEG = (70, 140, 255)
COLOR_BRAIN_ZERO = (90, 90, 90)
COLOR_BRAIN_POS = (255, 150, 40)

# --- Sprite rendering (render.py) ---
SPRITE_ANGLE_STEPS = 72      # rotation buckets for cached creature sprites (5 degrees)
SPRITE_CACHE_LIMIT = 8000    # rotated sprites kept before the cache is flushed
COLOR_BUCKETS = 11           # sprite tints for the color gene (odd: the default 0.5 is untinted)
COLOR_HUE_RANGE = 100        # degrees of hue shift across the color gene's range
NIGHT_MAX_ALPHA = 150
SIGNAL_RENDER_THRESHOLD = 0.6
COLOR_HIT = (255, 40, 30)

# --- Event ticker (game.py, E toggles) ---
CHRONICLE_MAX_EVENTS = 60          # newest events kept
CHRONICLE_SCAN_INTERVAL = 100      # ticks between lineage scans
CHRONICLE_LINEAGE_MIN_PEAK = 8     # a lineage dying out is reported if it ever had this many
CHRONICLE_DOMINANT_SHARE = 0.5     # share of its species that makes a lineage dominant
CHRONICLE_DOMINANT_MIN_POP = 10    # no dominance reports for smaller populations
CHRONICLE_RECORD_COOLDOWN = 1000   # ticks between reported Hall of Fame records of a species
CHRONICLE_GENERATION_STEP = 100
CHRONICLE_LONGEVITY_MIN = 2000     # longevity records below this age are not reported
TICKER_LINES = 8
TICKER_WIDTH = 560
TICKER_Y = 44                      # below the PAUSED banner
TICKER_FONT_SIZE = 17

# --- Names and biographies (game.py) ---
BIO_NOTABLE_KILLS = 3        # a creature dying with this many kills gets an obituary
BIO_NOTABLE_CHILDREN = 15    # ... or with this many children

# --- Behaviour labels (game.py, V toggles labels on every creature) ---
BEHAVIOR_FAST = 0.6          # share of max speed that counts as running (chasing, fleeing)
BEHAVIOR_REST_SPEED = 0.1    # share of max speed below which a creature is resting
BEHAVIOR_FLEE_SMELL = 0.6    # predator smell strength at which a running herbivore is fleeing
BEHAVIOR_THIRSTY = 0.6       # thirst input at which a creature heading for sensed water seeks it
BEHAVIOR_FONT_SIZE = 16

# --- Lineage colours (game.py, C toggles) ---
LINEAGE_SLOTS = 8                # largest lineages per species that get a colour
LINEAGE_SAMPLE_INTERVAL = 50     # ticks between lineage samples
LINEAGE_HISTORY = 400            # samples kept for the lineage chart
LINEAGE_COLORS = ((230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200),
                  (245, 130, 48), (145, 30, 180), (70, 240, 240), (240, 50, 230))
LINEAGE_OTHER_COLOR = (110, 110, 110)
LINEAGE_DISC_ALPHA = 110
assert len(LINEAGE_COLORS) == LINEAGE_SLOTS

# --- Thinking ---
THINK_INTERVAL = 2              # ticks between brain updates; creatures repeat their outputs between

# --- Curriculum (app.bootstrap attaches it; sim.curriculum.Curriculum) ---
CURRICULUM_ENABLED = True
CURRICULUM_FRESH_DIFFICULTY = 0.0   # start of a run whose brains are not all from files
CURRICULUM_TARGET_AGE = 1000        # ticks; mean age at death that earns a harder world
CURRICULUM_EASE_BELOW = 0.8         # ... and below this share of it the world gets easier
CURRICULUM_INTERVAL = 500           # ticks between difficulty adjustments
CURRICULUM_STEP = 0.05
CURRICULUM_MIN_DEATHS = 20          # deaths per species before the first adjustment
CURRICULUM_AGE_SMOOTHING = 0.02     # weight of each death in the moving average
# Factors at difficulty 0; difficulty 1 is the normal rules (factor 1).
CURRICULUM_EASY_FOOD = 2.0
CURRICULUM_EASY_UPKEEP = 0.5
CURRICULUM_EASY_THIRST = 0.25
CURRICULUM_EASY_IMPACT = 0.25
