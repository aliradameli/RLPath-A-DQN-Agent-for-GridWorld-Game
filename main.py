
import pygame
from grid_world import GridWorld


def main():
    game = GridWorld()

    running = True

    while running:

        for event in pygame.event.get():

            if event.type == pygame.QUIT:
                running = False

            game.handle_input(event)
        x , y = game.get_position()
        
        game.render()
        game.clock.tick(60)

    game.close()


if __name__ == "__main__":
    main()
