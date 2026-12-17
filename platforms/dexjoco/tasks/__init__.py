"""Native variant registry and physical solvers."""

from .barrier_solver import solve as solve_barrier
from .containers_solver import solve as solve_containers
from .foods_solver import solve as solve_foods
from .glasses_solver import solve as solve_glasses
from .hammer_solver import solve as solve_hammer
from .ipad_solver import solve as solve_ipad
from .ordered_glasses_solver import solve as solve_ordered_glasses
from .plants_solver import solve as solve_plants

TASKS = {
    "HammerGuard": ("hammer_guard", "HammerGuardEnv", "hammer_nail"),
    "GlassesBarrier": ("glasses_barrier", "GlassesBarrierEnv", "fold_glasses"),
    "GlassesContainers": ("glasses_containers", "GlassesContainersEnv", "fold_glasses"),
    "OrderedGlasses": ("ordered_glasses", "OrderedGlassesEnv", "fold_glasses"),
    "TwoFoods": ("two_foods", "TwoFoodsEnv", "pick_bucket"),
    "TwoPlants": ("two_plants", "TwoPlantsEnv", "water_plant"),
    "OrderedIpad": ("ordered_ipad", "OrderedIpadEnv", "bimanual_unlock_ipad"),
    "GlassesRegion": ("glasses_region", "GlassesRegionEnv", "fold_glasses"),
}
SOLVERS = {
    "OrderedGlasses": solve_ordered_glasses,
    "HammerGuard": solve_hammer,
    "GlassesBarrier": solve_barrier,
    "GlassesContainers": solve_containers,
    "TwoFoods": solve_foods,
    "OrderedIpad": solve_ipad,
    "GlassesRegion": solve_glasses,
    "TwoPlants": solve_plants,
}
