#!/usr/bin/python3
import signal
import sys
import melee

# This example program demonstrates how to use the Melee API to run a console,
#   setup controllers, and send button presses over to a console

# Configuration
PORT = 2
OPPONENT_PORT = 1
DEBUG = False
ADDRESS = "127.0.0.1"
SLIPPI_PATH = "/Users/shyam/Library/Application Support/Slippi Launcher/netplay/Slippi Dolphin.app"
ISO_PATH = "/Users/shyam/roms/Super Smash Bros. Melee (USA) (En,Ja) (v1.02).iso"
CONNECT_CODE = ""

# This logger object is useful for retroactively debugging issues in your bot
#   You can write things to it each frame, and it will create a CSV file describing the match
log = None
if DEBUG:
    log = melee.Logger()

# Create our Console object.
#   This will be one of the primary objects that we will interface with.
#   The Console represents the virtual or hardware system Melee is playing on.
#   Through this object, we can get "GameState" objects per-frame so that your
#       bot can actually "see" what's happening in the game
# Set HEADLESS = True to run without graphics (for Docker/training)
HEADLESS = False
# Set BLOCKING = True for training (Dolphin waits for bot), False for real-time
BLOCKING = False

console = melee.Console(path=SLIPPI_PATH,
                        slippi_address=ADDRESS,
                        logger=log,
                        copy_home_directory=False,
                        fullscreen=False,
                        gfx_backend="" if not HEADLESS else "Null",
                        disable_audio=HEADLESS,
                        save_replays=not HEADLESS,
                        blocking_input=BLOCKING)

# Create our Controller objects
#   Both controllers are virtual so two bots can play each other
controller_p1 = melee.Controller(console=console,
                                 port=OPPONENT_PORT,
                                 type=melee.ControllerType.STANDARD)

controller_p2 = melee.Controller(console=console,
                                 port=PORT,
                                 type=melee.ControllerType.STANDARD)

# This isn't necessary, but makes it so that Dolphin will get killed when you ^C
def signal_handler(sig, frame):
    console.stop()
    if DEBUG:
        log.writelog()
        print("") #because the ^C will be on the terminal
        print("Log file created: " + log.filename)
    print("Shutting down cleanly...")
    sys.exit(0)

signal.signal(signal.SIGINT, signal_handler)

# Run the console
console.run(iso_path=ISO_PATH)

# Connect to the console
print("Connecting to console...")
if not console.connect():
    print("ERROR: Failed to connect to the console.")
    sys.exit(-1)
print("Console connected")

# Plug our controllers in
#   Due to how named pipes work, this has to come AFTER running dolphin
print("Connecting controllers to console...")
if not controller_p1.connect():
    print("ERROR: Failed to connect controller P1.")
    sys.exit(-1)
if not controller_p2.connect():
    print("ERROR: Failed to connect controller P2.")
    sys.exit(-1)
print("Controllers connected")

framedata = melee.framedata.FrameData()

# Main loop
while True:
    # "step" to the next frame
    gamestate = console.step()
    if gamestate is None:
        continue

    # The console object keeps track of how long your bot is taking to process frames
    #   And can warn you if it's taking too long
    if console.processingtime * 1000 > 12:
        print("WARNING: Last frame took " + str(console.processingtime*1000) + "ms to process.")

    # What menu are we in?
    if gamestate.menu_state in [melee.Menu.IN_GAME, melee.Menu.SUDDEN_DEATH]:
        # NOTE: This is where your AI does all of its stuff!
        # Both bots execute their actions each frame

        # Bot 1 (P1) - Fox doing multishines
        if OPPONENT_PORT in gamestate.players:
            melee.techskill.multishine(ai_state=gamestate.players[OPPONENT_PORT], controller=controller_p1)

        # Bot 2 (P2) - Fox doing multishines
        if PORT in gamestate.players:
            melee.techskill.multishine(ai_state=gamestate.players[PORT], controller=controller_p2)

        # Log this frame's detailed info if we're in game
        if log:
            log.logframe(gamestate)
            log.writeframe()
    else:
        # Navigate menus for both players
        melee.MenuHelper.menu_helper_simple(gamestate,
                                            controller_p1,
                                            melee.Character.FOX,
                                            melee.Stage.YOSHIS_STORY,
                                            CONNECT_CODE,
                                            costume=0,
                                            autostart=False,
                                            swag=False)
        melee.MenuHelper.menu_helper_simple(gamestate,
                                            controller_p2,
                                            melee.Character.FOX,
                                            melee.Stage.YOSHIS_STORY,
                                            CONNECT_CODE,
                                            costume=1,
                                            autostart=True,
                                            swag=False)

        # If we're not in game, don't log the frame
        if log:
            log.skipframe()