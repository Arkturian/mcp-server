#!/bin/bash
# Aufgerufen von agentos-deploy am Kern, als root in /usr/local/src/<dienst> (#5382). In jedem Repo bytegleich: Was als
# root läuft, steht in agentos-betrieb (arkserver/usr/local/sbin/agentos-python-release), nicht hier.
exec /usr/local/sbin/agentos-python-release "$(basename "$PWD")"
