"""Místní trénink V10 přes více tratí. Do soutěže patří jen agent a jeho NPZ."""
from datetime import datetime
import os
from pathlib import Path
import random

os.environ["SDL_VIDEODRIVER"] = os.environ["SDL_AUDIODRIVER"] = "dummy"
os.chdir(Path(__file__).resolve().parent)
import numpy as np
import pygame
from constants import TILESIZE, car_path_png, car_path_xml, tile_path_png, tile_path_xml
from core.car_manager import Car_manager
from core.course import lap_route
from core.TextureAtlas import TextureAtlas
from core.tracks import load_track, map_path
from my_sprites.AI_car import AI_car
from students.agents.HelecoreV10 import HelecoreV10

SAVES = Path("students/saves")
ORIGINAL = SAVES / "helecore_v10.npz"


def load_maps():
    pygame.init()
    pygame.display.set_mode((1, 1))
    tiles = TextureAtlas(tile_path_png, tile_path_xml, scale_to=(TILESIZE, TILESIZE), scale_mode="smooth")
    cars = TextureAtlas(car_path_png, car_path_xml, add_alias_without_ext=True,
                        scale_to=(64, 128), scale_mode="smooth")
    for atlas in (tiles, cars):
        atlas.load()
        atlas.convert_all()
    AI_car.set_atlas(cars)
    maps = {}
    for name in ["DefaultRace"] + [f"HCTest{i:02}" for i in range(1, 25)]:
        track = load_track(map_path(name), tiles, TILESIZE)
        route = lap_route(track.tmap.grid, (8, 5))
        maps[name] = track.blocks, route, [wall.rect for wall in track.blocks.sprites]
    return maps


def race(weights, track):
    blocks, route, walls = track
    brain = HelecoreV10()
    brain.set_parameters(weights)
    car = Car_manager._car(brain, jitter=False)
    for step in range(2250):
        old = car.pos.x
        car.update((step+1)/45-step/45, None, blocks)
        car.check_gate(old, route)
        if car.stop_reason or car.rect.collidelist(walls) != -1:
            return None
        if car.visited == len(route):
            return step + 1
    return None


def total(weights, tracks):
    ticks = 0
    for track in tracks:
        result = race(weights, track)
        if result is None:
            return float("inf")
        ticks += result
    return ticks


def read_weights(path):
    with np.load(path, allow_pickle=False) as data:
        brain = HelecoreV10()
        brain.set_parameters(data)
        return brain.get_parameters()


def main(rounds=5, children=6):
    print("Trénink V10 na 25 mapách. Původní soubory zůstanou beze změny.")
    maps = load_maps()
    source = ORIGINAL
    best = read_weights(source)
    score = total(best, maps.values())
    for path in sorted(SAVES.glob("hc10_auto_*.npz"), reverse=True):
        try:
            candidate = read_weights(path)
        except (ValueError, KeyError, OSError):
            continue
        value = total(candidate, maps.values())
        if value < score:
            best, score, source = candidate, value, path
        break
    print(f"Start: {source.name}, součet časů {score/45:.3f} s")
    for epoch in range(rounds):
        names = ["DefaultRace"] + random.sample(list(maps)[1:], 5)
        subset = [maps[name] for name in names]
        cutoff = total(best, subset)
        finalists = []
        print(f"Generace {epoch+1}/{rounds}  " + ", ".join(names))
        for _ in range(children):
            brain = HelecoreV10()
            brain.set_parameters(best)
            brain.mutate()
            weights = brain.get_parameters()
            value = total(weights, subset)
            if value < cutoff:
                finalists.append((value, weights))
        for _, weights in sorted(finalists, key=lambda item: item[0])[:2]:
            value = total(weights, maps.values())
            if value < score:
                name = "hc10_auto_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".npz"
                path = SAVES / name
                with path.open("xb") as file:
                    np.savez(file, **weights)
                source, best, score = path, weights, value
                print(f"Zlepšení na 25 mapách: {score/45:.3f} s, uloženo {name}")
        print(f"Nejlepší součet: {score/45:.3f} s")
    print("Hotovo. Pro porovnání v Benchmarku použij:")
    print("HelecoreV10:" + source.name)
    print("DefaultRace:", round(race(best, maps["DefaultRace"])/45, 3), "s")


if __name__ == "__main__":
    try:
        main()
    finally:
        pygame.quit()
