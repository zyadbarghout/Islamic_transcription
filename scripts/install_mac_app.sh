#!/bin/sh
set -eu

# Build ~/Applications/Bayān.app: one click starts Bayān and opens the studio;
# while it runs, the same app offers "Stop Bayān". Nothing starts at login.

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
APP="$HOME/Applications/Bayān.app"
SCRIPT=$(mktemp)
trap 'rm -f "$SCRIPT"' EXIT

cat > "$SCRIPT" <<APPLESCRIPT
on run
	set bayan to quoted form of "$ROOT/scripts/bayan.sh"
	if (do shell script bayan & " status --quiet") is "running" then
		set choice to button returned of (display dialog "Bayān is running." buttons {"Stop Bayān", "Open studio"} default button "Open studio" with title "Bayān")
		if choice is "Stop Bayān" then
			do shell script bayan & " stop"
			display notification "Nothing is running or listening." with title "Bayān stopped"
		else
			open location "http://localhost:8000"
		end if
	else
		display notification "Loading speech recognition and translation…" with title "Starting Bayān"
		try
			do shell script bayan & " start"
			open location "http://localhost:8000"
		on error message
			display dialog "Bayān could not start: " & message buttons {"OK"} with title "Bayān" with icon stop
		end try
	end if
end run
APPLESCRIPT

mkdir -p "$HOME/Applications"
rm -rf "$APP"
osacompile -o "$APP" "$SCRIPT"
echo "Built $APP. Start Bayān from it (or scripts/bayan.sh start); nothing starts at login."
