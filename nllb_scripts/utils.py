import regex as re
import signal

def detect_slots(text):
	"""
		Detect slots to be filled in a text. Slots should be marked with brackets [ ] 
	"""

	pattern = re.compile(r'\[(.+?)\]')
	return re.findall(pattern, text)

class ProtectedLoop():

	def __init__(self, triggers = [signal.SIGINT, signal.SIGTERM]):

		self.triggered = False
		for trig in triggers:
			signal.signal(trig, self.exit)

	def __enter__(self):
		self.triggered = False
		return self

	def __exit__(self, *args):
		self.triggered = False

	def exit(self, *args):
		self.triggered = True