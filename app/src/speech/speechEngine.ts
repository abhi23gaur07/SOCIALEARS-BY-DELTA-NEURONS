export class SpeechEngine {
  private voices: SpeechSynthesisVoice[] = [];
  private recognition: any = null;
  private isListening = false;

  initTTS(): void {
    if (!("speechSynthesis" in window)) return;
    const loadVoices = () => {
      this.voices = window.speechSynthesis.getVoices();
    };
    loadVoices();
    window.speechSynthesis.onvoiceschanged = loadVoices;
    // Pre-warm utterance queue silently so first spoken sentence starts in <60ms
    try {
      const warm = new SpeechSynthesisUtterance("");
      warm.volume = 0;
      window.speechSynthesis.speak(warm);
    } catch {
      // Ignore autoplay blocks prior to user gesture
    }
  }

  speakOffline(text: string): number {
    const t0 = performance.now();
    if (!("speechSynthesis" in window) || !text.trim()) return 0;
    window.speechSynthesis.cancel();
    const utt = new SpeechSynthesisUtterance(text);

    // Prefer local offline Indian English / English OS voice
    const localVoice =
      this.voices.find((v) => v.localService && v.lang.startsWith("en-IN")) ??
      this.voices.find((v) => v.localService && v.lang.startsWith("en")) ??
      this.voices.find((v) => v.localService) ??
      this.voices[0];

    if (localVoice) utt.voice = localVoice;
    utt.lang = localVoice?.lang ?? "en-IN";
    utt.rate = 0.98;
    utt.pitch = 1.0;
    window.speechSynthesis.speak(utt);
    return Math.round((performance.now() - t0) * 10) / 10;
  }

  hasWebSpeechASR(): boolean {
    return Boolean((window as any).SpeechRecognition || (window as any).webkitSpeechRecognition);
  }

  startSpeechRecognition(callbacks: {
    onInterim: (text: string) => void;
    onFinal: (text: string) => void;
    onError: (msg: string) => void;
    onEnd: () => void;
  }): void {
    const SR = (window as any).SpeechRecognition || (window as any).webkitSpeechRecognition;
    if (!SR) {
      callbacks.onError("Browser SpeechRecognition unavailable — use Quick Counter Phrases or Text Input offline.");
      callbacks.onEnd();
      return;
    }

    if (this.isListening && this.recognition) {
      this.stopSpeechRecognition();
      return;
    }

    const rec = new SR();
    rec.lang = "en-IN";
    rec.interimResults = true;
    rec.continuous = false;
    rec.maxAlternatives = 1;

    rec.onresult = (event: any) => {
      let interim = "";
      let finalStr = "";
      for (let i = event.resultIndex; i < event.results.length; i++) {
        const transcript = event.results[i][0].transcript;
        if (event.results[i].isFinal) {
          finalStr += transcript;
        } else {
          interim += transcript;
        }
      }
      if (interim) callbacks.onInterim(interim);
      if (finalStr) callbacks.onFinal(finalStr);
    };

    rec.onerror = (event: any) => {
      const errCode = event?.error ?? "unknown";
      if (errCode === "network") {
        callbacks.onError(
          "Browser SpeechRecognition requires internet in Chrome. In pure Offline Mode, use Quick Counter Phrases or type below to drive the 3D ISL Avatar."
        );
      } else {
        callbacks.onError(`Mic error: ${errCode}`);
      }
    };

    rec.onend = () => {
      this.isListening = false;
      callbacks.onEnd();
    };

    this.recognition = rec;
    this.isListening = true;
    rec.start();
  }

  stopSpeechRecognition(): void {
    if (this.recognition && this.isListening) {
      try {
        this.recognition.stop();
      } catch {
        // ignore
      }
    }
    this.isListening = false;
  }
}
