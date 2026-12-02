
import pygame
from enum import Enum


class Direction(Enum):
    UP = (0, -1)
    DOWN = (0, 1)
    LEFT = (-1, 0)
    RIGHT = (1, 0)


class GridWorld:
    def __init__(self, rows=6, cols=6, cell_size=90):
        pygame.init()

        self.rows = rows
        self.cols = cols
        self.cell_size = cell_size

        self.width = cols * cell_size
        self.height = rows * cell_size + 80

        self.screen = pygame.display.set_mode(
            (self.width, self.height)
        )
        pygame.display.set_caption("GridWorld")

        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("Arial", 24)
        self.small_font = pygame.font.SysFont("Arial", 18)

        # Colors
        self.BG_COLOR = (25, 28, 35)
        self.GRID_COLOR = (65, 70, 80)
        self.PLAYER_COLOR = (70, 150, 255)
        self.GOAL_COLOR = (70, 200, 120)
        self.OBSTACLE_COLOR = (190, 75, 75)
        self.TEXT_COLOR = (240, 240, 240)

        # Game configuration
        self.start = (0, rows - 1)
        self.goal = (cols - 1, 0)

        self.obstacles = {
            (1, 1),
            (2, 1),
            (4, 2),
            (1, 3),
            (3, 3),
            (4, 4)
        }

        self.reset()

    # -------------------------
    # Game state
    # -------------------------

    def reset(self):
        """Reset the player to the starting position."""
        self.player_position = self.start
        self.steps = 0

    def get_position(self):
        """Return the player's current position."""
        return self.player_position

    def get_steps(self):
        """Return the number of movement attempts."""
        return self.steps

    def is_goal_reached(self):
        """Check whether the player has reached the goal."""
        return self.player_position == self.goal

    # -------------------------
    # Movement
    # -------------------------

    def move(self, direction):
        """
        Move the player in the given direction.

        Returns:
            bool: True if the player moved, False otherwise.
        """

        if not isinstance(direction, Direction):
            raise ValueError("Invalid direction")

        if self.is_goal_reached():
            return False

        self.steps += 1

        dx, dy = direction.value

        x, y = self.player_position

        next_position = (x + dx, y + dy)

        # Check grid boundaries
        next_x, next_y = next_position

        if not (
            0 <= next_x < self.cols
            and 0 <= next_y < self.rows
        ):
            return False

        # Check obstacles
        if next_position in self.obstacles:
            return False

        self.player_position = next_position

        return True

    # -------------------------
    # Input handling
    # -------------------------

    def handle_input(self, event):
        """Handle keyboard input."""

        if event.type != pygame.KEYDOWN:
            return

        key_mapping = {
            pygame.K_w: Direction.UP,
            pygame.K_s: Direction.DOWN,
            pygame.K_a: Direction.LEFT,
            pygame.K_d: Direction.RIGHT
        }

        if event.key in key_mapping:
            self.move(key_mapping[event.key])

        elif event.key == pygame.K_r:
            self.reset()

    # -------------------------
    # Rendering
    # -------------------------

    def render(self):
        self.screen.fill(self.BG_COLOR)

        self._draw_grid()
        self._draw_obstacles()
        self._draw_goal()
        self._draw_player()
        self._draw_hud()

        pygame.display.flip()

    def _draw_grid(self):
        for row in range(self.rows):
            for col in range(self.cols):

                rect = pygame.Rect(
                    col * self.cell_size,
                    row * self.cell_size,
                    self.cell_size,
                    self.cell_size
                )

                pygame.draw.rect(
                    self.screen,
                    self.GRID_COLOR,
                    rect,
                    1
                )

    def _draw_obstacles(self):
        for x, y in self.obstacles:

            rect = pygame.Rect(
                x * self.cell_size + 5,
                y * self.cell_size + 5,
                self.cell_size - 10,
                self.cell_size - 10
            )

            pygame.draw.rect(
                self.screen,
                self.OBSTACLE_COLOR,
                rect,
                border_radius=8
            )

    def _draw_goal(self):
        x, y = self.goal

        rect = pygame.Rect(
            x * self.cell_size + 10,
            y * self.cell_size + 10,
            self.cell_size - 20,
            self.cell_size - 20
        )

        pygame.draw.rect(
            self.screen,
            self.GOAL_COLOR,
            rect,
            border_radius=12
        )

    def _draw_player(self):
        x, y = self.player_position

        center = (
            x * self.cell_size + self.cell_size // 2,
            y * self.cell_size + self.cell_size // 2
        )

        pygame.draw.circle(
            self.screen,
            self.PLAYER_COLOR,
            center,
            self.cell_size // 3
        )

    def _draw_hud(self):
        hud_y = self.rows * self.cell_size

        pygame.draw.rect(
            self.screen,
            (35, 39, 48),
            (0, hud_y, self.width, 80)
        )

        steps_text = self.font.render(
            f"Steps: {self.steps}",
            True,
            self.TEXT_COLOR
        )

        self.screen.blit(steps_text, (15, hud_y + 10))

        if self.is_goal_reached():
            status = "Goal reached!"
        else:
            status = "WASD: Move | R: Reset"

        status_text = self.small_font.render(
            status,
            True,
            self.TEXT_COLOR
        )

        self.screen.blit(status_text, (15, hud_y + 45))

    # -------------------------
    # Cleanup
    # -------------------------

    def close(self):
        pygame.quit()



