# from https://github.com/vladfi1/slippi-ai/blob/7ddb62b33a58fb795e7302fddb916a209228dcc5/slippi_ai/dolphin.py
import abc
import atexit
import dataclasses
import logging
import os
from typing import Dict, Iterator, Mapping, Optional

import fancyflags as ff
import melee
import portpicker
from melee.console import (
    DolphinBuild,
    DolphinVersion,
    DumpConfig,
    default_dolphin_install_path,
    get_dolphin_version,
)


class Player(abc.ABC):

    @abc.abstractmethod
    def controller_type(self) -> melee.ControllerType:
        pass

    @abc.abstractmethod
    def menuing_kwargs(self) -> Dict:
        pass


class Human(Player):

    def controller_type(self) -> melee.ControllerType:
        return melee.ControllerType.GCN_ADAPTER

    def menuing_kwargs(self) -> Dict:
        return {}


@dataclasses.dataclass
class CPU(Player):
    character: melee.Character = melee.Character.FOX
    level: int = 9

    def controller_type(self) -> melee.ControllerType:
        return melee.ControllerType.STANDARD

    def menuing_kwargs(self) -> Dict:
        return dict(character_selected=self.character, cpu_level=self.level)


@dataclasses.dataclass
class AI(Player):
    character: melee.Character = melee.Character.FOX

    def controller_type(self) -> melee.ControllerType:
        return melee.ControllerType.STANDARD

    def menuing_kwargs(self) -> Dict:
        return dict(character_selected=self.character)


def is_menu_state(gamestate: melee.GameState) -> bool:
    return gamestate.menu_state not in [melee.Menu.IN_GAME, melee.Menu.SUDDEN_DEATH]


def is_game_state(gamestate: melee.GameState) -> bool:
    return gamestate.menu_state in (melee.Menu.IN_GAME, melee.Menu.SUDDEN_DEATH)


INITIAL_FRAME = -123


class ConnectFailed(Exception):
    """Raised when we fail to connect to the console."""


GAME_WINDOW = "^Dolphin$"
MENU_WINDOW = "^Faster Melee"


def _set_ini(path: str, section: str, values: dict[str, str]) -> None:
    import configparser

    config = configparser.ConfigParser()
    config.optionxform = str
    config.read(path)
    if not config.has_section(section):
        config.add_section(section)
    for key, value in values.items():
        config.set(section, key, value)
    with open(path, "w") as handle:
        config.write(handle)


def _place_windows(console: melee.Console) -> None:
    """Draw the game in its own window, separate from the menu, with no overlays."""
    config = console._get_dolphin_config_path()
    _set_ini(os.path.join(config, "Dolphin.ini"), "Display", {"RenderToMain": "False"})
    _set_ini(os.path.join(config, "GFX.ini"), "Settings", {"ShowFPS": "False"})


def show_game_window() -> bool:
    """Put a rendering Dolphin's game window above its menu window.

    There is no window manager on the virtual display, so stacking is whatever
    we ask for. True once the game window exists.
    """
    import subprocess

    def search(title: str) -> list[str]:
        return subprocess.run(
            ["xdotool", "search", "--name", title],
            capture_output=True, text=True, check=False,
        ).stdout.split()

    for window in search(MENU_WINDOW):
        subprocess.run(["xdotool", "windowmove", window, "5000", "5000"], check=False)
    games = search(GAME_WINDOW)
    for window in games:
        subprocess.run(["xdotool", "windowraise", window], check=False)
    return bool(games)


class Dolphin:

    def __init__(
        self,
        path: str,
        iso: str,
        players: Mapping[int, Player],
        stage: melee.Stage = melee.Stage.FINAL_DESTINATION,
        online_delay: int = 0,  # overrides Console's default of 2
        blocking_input: bool = True,
        console_timeout: Optional[float] = None,
        slippi_port: Optional[int] = None,  # Picked automatically if None
        save_replays=False,  # Override default in Console
        replay_dir: Optional[str] = None,  # Directory to save replays
        env_vars: Optional[dict] = None,
        headless: bool = False,
        render: Optional[bool] = None,  # Render even when running headless.
        connect_code: Optional[str] = None,
        copy_home_directory: bool = False,
        min_slp_version: Optional[tuple[int, int, int]] = (3, 18, 0),
        enable_ffw: bool = False,
        **console_kwargs,
    ) -> None:
        self._players = players
        self.stage = stage
        self.min_slp_version = min_slp_version
        self._cpu_ports = [
            port for port, player in players.items() if isinstance(player, CPU)
        ]
        self._cpu_released = False

        platform = None

        # TODO: some of this logic should be moved to Console
        path = path or default_dolphin_install_path()[0]
        try:
            version = get_dolphin_version(path)
        except Exception:
            # Check if it's mainline dolphin (has dolphin-emu-nogui or similar)
            # Note: Slippi Dolphin is NOT mainline - don't include it here
            is_mainline = os.path.exists(os.path.join(path, "dolphin-emu-nogui")) or (
                os.path.exists(os.path.join(path, "Dolphin.app"))
                and not os.path.exists(os.path.join(path, "Slippi Dolphin.app"))
            )
            version = type("Version", (), {"mainline": is_mainline, "build": None})()

        if render is None:
            render = not headless

        if not render:
            console_kwargs.update(gfx_backend="Null")

        if headless:
            console_kwargs.update(
                disable_audio=True,
            )
            console_kwargs.update(gfx_backend="Null")
            if version.mainline:
                platform = "headless"
                # console_kwargs.update(emulation_speed=0)

            if version.build is DolphinBuild.EXI_AI:
                print("Using EXI-AI build...")
                console_kwargs.update(
                    use_exi_inputs=True,
                    enable_ffw=enable_ffw,
                )
            elif not version.mainline:
                raise ValueError(
                    "Headless requires mainline dolphin or a custom dolphin build. "
                    "See https://github.com/vladfi1/libmelee?tab=readme-ov-file#setup-instructions"
                )

        slippi_port = slippi_port or portpicker.pick_unused_port()

        self.menu_helper = melee.MenuHelper()

        # Monkey-patch get_dolphin_version to handle mainline Dolphin without Slippi strings
        import melee.console as melee_console

        original_get_version = melee_console.get_dolphin_version

        def patched_get_dolphin_version(exe_path):
            try:
                return original_get_version(exe_path)
            except (AssertionError, ValueError):
                # Mainline Dolphin doesn't have Slippi version strings
                return DolphinVersion(
                    mainline=True, version="mainline", build=DolphinBuild.NETPLAY
                )

        melee_console.get_dolphin_version = patched_get_dolphin_version

        console = melee.Console(
            path=path,
            online_delay=online_delay,
            blocking_input=blocking_input,
            polling_mode=console_timeout is not None,
            polling_timeout=console_timeout,
            slippi_port=slippi_port,
            copy_home_directory=copy_home_directory,
            setup_gecko_codes=True,
            save_replays=save_replays,
            replay_dir=replay_dir,
            **console_kwargs,
        )
        atexit.register(console.stop)
        self.console = console
        if console_kwargs.get("gfx_backend") not in (None, "", "Null"):
            _place_windows(console)

        self.controllers: Mapping[int, melee.Controller] = {}
        self._menuing_controllers: list[tuple[melee.Controller, CPU | AI]] = []
        self._autostart = True
        self._connect_code = connect_code

        for port, player in players.items():
            skip_controller = False

            if isinstance(player, Human):
                self._autostart = False
                # Don't overwrite user's controller config
                if copy_home_directory:
                    skip_controller = True

            if skip_controller:
                continue

            controller = melee.Controller(console, port, player.controller_type())
            self.controllers[port] = controller

            # Add both CPU and AI to menuing controllers
            if isinstance(player, (CPU, AI)):
                self._menuing_controllers.append((controller, player))

        # Check if this is Slippi Dolphin (not mainline)
        is_slippi = os.path.exists(os.path.join(path, "Slippi Dolphin.app"))

        # Force interpreter mode on macOS to avoid JIT errors (2GB boundary, WriteRest op out of range)
        import configparser
        import platform as plat

        if (
            plat.system() == "Darwin"
            and hasattr(console, "temp_dir")
            and console.temp_dir
        ):
            config_path = os.path.join(console.temp_dir, "Config", "Dolphin.ini")
            try:
                os.makedirs(os.path.dirname(config_path), exist_ok=True)
                config = configparser.ConfigParser()
                if os.path.exists(config_path):
                    config.read(config_path)
                if "Core" not in config:
                    config["Core"] = {}
                config["Core"]["CPUCore"] = "0"  # 0 = Interpreter (no JIT)
                with open(config_path, "w") as f:
                    config.write(f)
                logging.info(f"Set interpreter mode in {config_path}")
            except Exception as e:
                logging.warning(f"Failed to set interpreter mode: {e}")

        # For Slippi, don't pass platform or environment_vars to avoid mainline-only errors
        if is_slippi:
            console.run(iso_path=iso)
        else:
            run_kwargs = {
                "iso_path": iso,
                "environment_vars": env_vars,
            }
            if platform is not None:
                run_kwargs["platform"] = platform
            console.run(**run_kwargs)

        logging.info("Connecting to console...")
        if not console.connect():
            logging.error(
                f"PID {os.getpid()}: failed to connect to the console"
                f" {console.temp_dir} on port {slippi_port}"
            )

            raise ConnectFailed(
                f"Failed to connect to the console on port {slippi_port}."
            )
        logging.info("Connected to console")

        for controller in self.controllers.values():
            if not controller.connect():
                self.stop()
                raise ConnectFailed("Failed to connect the controller.")

    def next_gamestate(self) -> melee.GameState:
        gamestate = self.console.step()
        if gamestate is None:
            raise TimeoutError("Console timed out.")

        # Perform some checks at the start of the game
        if is_game_state(gamestate) and gamestate.frame == INITIAL_FRAME:
            assert self.console.slp_version_tuple is not None

            if (
                self.min_slp_version is not None
                and self.console.slp_version_tuple < self.min_slp_version
            ):
                raise RuntimeError(
                    f"Slippi version {self.console.slp_version_tuple} is too old. "
                    f"Minimum required is {self.min_slp_version}."
                )

            # Phillip doesn't work well on unfrozen stadium
            if (
                self.console.slp_version_tuple >= (3, 19, 0)
                and gamestate.stage is melee.Stage.POKEMON_STADIUM
                and not self.console.is_frozen_ps
            ):
                logging.warning("Playing on unfrozen stadium")

            # Check that we picked the desired characters
            for controller, player in self._menuing_controllers:
                gs_player = gamestate.players[controller.port]
                desired_character = player.character
                actual_character = gs_player.character
                if actual_character != desired_character:
                    raise ValueError(
                        f"Port {controller.port}: expected character "
                        f"{desired_character.name}, got {actual_character.name}"
                    )

        return gamestate

    def _cpu_ready(self, gamestate: melee.GameState) -> bool:
        """True once every CPU port is actually a CPU at the requested level."""
        for port in self._cpu_ports:
            player = self._players[port]
            state = gamestate.players.get(port)
            if state is None:
                return False
            if getattr(state, "cpu_level", 0) != player.level:
                return False
        return True

    def _should_autostart(
        self, gamestate: melee.GameState, index: int, menu_frames: int
    ) -> bool:
        """Don't press start until CPU slots are set. 30 frames is too early."""
        if not (self._autostart and index == 0):
            return False
        if self._cpu_ports:
            # Give the slider time, then start even if CSS telemetry is incomplete.
            return menu_frames > 240
        return menu_frames > 30

    def _release_cpu_controllers(self) -> None:
        """Stop writing pads on CPU ports so Melee's CPU AI can actually play.

        Do not close the pipe: the EXI-AI build stops emitting frames if a
        connected port disappears mid-match.
        """
        if self._cpu_released or not self._cpu_ports:
            return
        for port in list(self._cpu_ports):
            controller = self.controllers.get(port)
            if controller is None:
                continue
            try:
                controller.release_all()
                controller.flush()
            except Exception:
                pass
            if controller in self.console.controllers:
                self.console.controllers.remove(controller)
        self._cpu_released = True

    def _navigate_menus(self, gamestate: melee.GameState) -> melee.GameState:
        menu_frames = 0
        while is_menu_state(gamestate):
            if menu_frames > 1800:
                details = []
                for port in (1, 2):
                    state = gamestate.players.get(port)
                    if state is None:
                        details.append(f"p{port}=missing")
                        continue
                    details.append(
                        f"p{port} char={getattr(state.character, 'name', state.character)}"
                        f" cpu={getattr(state, 'cpu_level', None)}"
                        f" status={getattr(state.controller_status, 'name', state.controller_status)}"
                        f" coin={getattr(state, 'coin_down', None)}"
                        f" cursor={getattr(getattr(state, 'cursor', None), 'x', None)}"
                    )
                raise TimeoutError(
                    f"stuck in menus for {menu_frames} frames; "
                    + ", ".join(details)
                )
            for i, (controller, player) in enumerate(self._menuing_controllers):
                self.menu_helper.menu_helper_simple(
                    gamestate,
                    controller,
                    stage_selected=self.stage,
                    connect_code=self._connect_code,
                    autostart=self._should_autostart(gamestate, i, menu_frames),
                    swag=False,
                    costume=i,
                    **player.menuing_kwargs(),
                )
            gamestate = self.next_gamestate()
            menu_frames += 1
        return gamestate

    def step(self) -> melee.GameState:
        gamestate = self.next_gamestate()
        if is_menu_state(gamestate):
            gamestate = self._navigate_menus(gamestate)
        return gamestate

    def iter_gamestates(
        self, skip_menu_frames: bool = True
    ) -> Iterator[melee.GameState]:
        while True:
            gamestate = self.next_gamestate()
            if is_menu_state(gamestate):
                if not skip_menu_frames:
                    yield gamestate
                gamestate = self._navigate_menus(gamestate)
            yield gamestate

    def stop(self):
        if hasattr(self, "controllers"):
            for controller in self.controllers.values():
                controller.disconnect()
        if hasattr(self, "console"):
            self.console.stop()

    def __del__(self):
        try:
            self.stop()
        except Exception:
            pass

    def multi_step(self, n: int):
        for _ in range(n):
            self.step()


_field = lambda f: dataclasses.field(default_factory=f)


@dataclasses.dataclass
class DolphinConfig:
    """Configure dolphin for evaluation."""

    path: Optional[str] = None  # Path to folder containing the dolphin executable
    iso: Optional[str] = None  # Path to melee 1.02 iso.
    copy_home_directory: bool = (
        False  # Copy the dolphin home directory to a temp location.
    )
    stage: melee.Stage = melee.Stage.RANDOM_STAGE  # Which stage to play on.
    online_delay: int = 0  # Simulate online delay.
    blocking_input: bool = True  # Have game wait for AIs to send inputs.
    console_timeout: Optional[float] = (
        None  # Seconds to wait for console inputs before throwing an error.
    )
    slippi_port: Optional[int] = None  # Local ip port to communicate with dolphin.
    fullscreen: bool = False  # Run dolphin in full screen mode
    render: Optional[bool] = (
        None  # Render frames. Only disable if using vladfi1\'s slippi fork.
    )
    save_replays: bool = False  # Save slippi replays to the usual location.
    replay_dir: Optional[str] = None  # Directory to save replays to.
    gfx_backend: str = ""  # Graphics backend to use.
    disable_audio: bool = False  # Disable dolphin audio.
    headless: bool = True  # Headless configuration: exi + ffw, no graphics or audio.
    emulation_speed: float = 1.0  # Set to 0 for unlimited speed. Mainline only.
    infinite_time: bool = False  # Infinite time no stocks.
    log_level: int = 3  # WARN; 0 to disable
    log_types: list[str] = dataclasses.field(default_factory=["SLIPPI"].copy)
    dump: DumpConfig = _field(DumpConfig)  # For framedumping.

    # For online play
    connect_code: Optional[str] = None
    user_json_path: Optional[str] = None

    def to_kwargs(self) -> dict:
        kwargs = dataclasses.asdict(self)
        del kwargs["dump"]
        kwargs["dump_config"] = self.dump
        return kwargs

    @classmethod
    def kwargs_from_flags(cls, flags: dict) -> dict:
        kwargs = flags.copy()
        del kwargs["dump"]
        kwargs["dump_config"] = DumpConfig(**flags["dump"])
        return kwargs


# TODO: replace usage with the above dataclass
DOLPHIN_FLAGS = dict(
    path=ff.String(None, "Path to folder containing the dolphin executable."),
    iso=ff.String(None, "Path to melee 1.02 iso."),
    stage=ff.EnumClass(
        melee.Stage.RANDOM_STAGE, melee.Stage, "Which stage to play on."
    ),
    online_delay=ff.Integer(0, "Simulate online delay."),
    blocking_input=ff.Boolean(True, "Have game wait for AIs to send inputs."),
    slippi_port=ff.Integer(None, "Local ip port to communicate with dolphin."),
    fullscreen=ff.Boolean(False, "Run dolphin in full screen mode."),
    render=ff.Boolean(
        None, "Render frames. Only disable if using vladfi1's slippi fork."
    ),
    save_replays=ff.Boolean(False, "Save slippi replays to the usual location."),
    replay_dir=ff.String(None, "Directory to save replays to."),
    headless=ff.Boolean(
        False, "Headless configuration: exi + ffw, no graphics or audio."
    ),
    emulation_speed=ff.Float(1.0),
    infinite_time=ff.Boolean(False, "Infinite time no stocks."),
    log_level=ff.Integer(3, "Dolphin log level, defaults to WARN."),
    log_types=ff.StringList(["SLIPPI"], "Enabled logging categories."),
    disable_audio=ff.Boolean(False, "Disable dolphin audio."),
)
