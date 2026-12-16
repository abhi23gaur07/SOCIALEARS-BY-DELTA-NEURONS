export class SpeechEngine {
  private voices: SpeechSynthesisVoice[] = [];
  private recognition: any = null;
  public isListening = false;
  private keepAlive = false;

  initTTS(): void {
    if (!("speechSynthesis" in window)) return;
    const loadVoices = () => {
      this.voices = window.speechSynthesis.getVoices();
    };
    loadVoices();
    window.speechSynthesis.onvoiceschanged = loadVoices;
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

  startContinuousRecognition(callbacks: {
    onInterim: (text: string) => void;
    onFinal: (text: string) => void;
    onError: (msg: string) => void;
    onStateChange: (listening: boolean) => void;
  }): void {
    const SR = (window as any).SpeechRecognition || (window as any).webkitSpeechRecognition;
    if (!SR) {
      callbacks.onError("Browser SpeechRecognition unavailable — type live below or tap Quick Counter Phrases offline.");
      callbacks.onStateChange(false);
      return;
    }

    if (this.isListening) {
      this.stopSpeechRecognition();
      callbacks.onStateChange(false);
      return;
    }

    const startInstance = () => {
      const rec = new SR();
      rec.lang = "en-IN";
      rec.interimResults = true;
      rec.continuous = true;
      rec.maxAlternatives = 1;

      let committedLen = 0;

      rec.onresult = (event: any) => {
        let interim = "";
        let finalChunk = "";
        for (let i = event.resultIndex; i < event.results.length; i++) {
          const transcript = event.results[i][0].transcript;
          if (event.results[i].isFinal) {
            finalChunk += transcript + " ";
          } else {
            interim += transcript;
          }
        }
        if (interim.trim()) {
          callbacks.onInterim(interim.trim());
        }
        if (finalChunk.trim()) {
          committedLen += finalChunk.length;
          callbacks.onFinal(finalChunk.trim());
        }
        void committedLen;
      };

      rec.onerror = (event: any) => {
        const errCode = event?.error ?? "unknown";
        if (errCode === "network") {
          this.keepAlive = false;
          this.isListening = false;
          callbacks.onStateChange(false);
          callbacks.onError(
            "Chrome SpeechRecognition needs internet. In Airplane Mode, type directly (avatar signs live as you type!) or tap Quick Counter Phrases."
          );
        } else if (errCode !== "no-speech" && errCode !== "aborted") {
          callbacks.onError(`Mic warning: ${errCode}`);
        }
      };

      rec.onend = () => {
        if (this.keepAlive) {
          try {
            rec.start();
            return;
          } catch {
            // Fall through if restart blocked
          }
        }
        this.isListening = false;
        callbacks.onStateChange(false);
      };

      this.recognition = rec;
      this.isListening = true;
      this.keepAlive = true;
      callbacks.onStateChange(true);
      rec.start();
    };

    startInstance();
  }

  stopSpeechRecognition(): void {
    this.keepAlive = false;
    this.isListening = false;
    if (this.recognition) {
      try {
        this.recognition.stop();
      } catch {
        // ignore
      }
    }
  }
}
