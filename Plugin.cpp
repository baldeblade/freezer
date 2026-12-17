// ============================================================================
//  SPECTRAL FREEZE - spectral freeze / blur / shift (VST3), single-file JUCE
//  STFT 2048, 75% overlap, Hann. Modes: Glass / Cloud / Metallic.
//  GUI: real-time 3D spectrum terrain (drag to orbit) + 3D knobs.
// ============================================================================
#include <juce_audio_utils/juce_audio_utils.h>
#include <juce_dsp/juce_dsp.h>
#include <array>
#include <vector>
#include <complex>
#include <cmath>
#include <atomic>
#include <functional>

using namespace juce;

//==============================================================================
//  Parameters
//==============================================================================
static AudioProcessorValueTreeState::ParameterLayout createLayout()
{
    AudioProcessorValueTreeState::ParameterLayout layout;
    using NR  = NormalisableRange<float>;
    using Fmt = std::function<String (float, int)>;

    auto addF = [&layout] (const char* id, const char* name, NR range, float def, Fmt fmt)
    {
        auto attrs = AudioParameterFloatAttributes().withStringFromValueFunction (fmt);
        layout.add (std::make_unique<AudioParameterFloat> (ParameterID { id, 1 }, name, range, def, attrs));
    };

    Fmt pct   = [] (float v, int) { return String (roundToInt (v * 100.0f)) + " %"; };
    Fmt bins  = [] (float v, int) { const int i = roundToInt (v); return String (i > 0 ? "+" : "") + String (i) + " bins"; };
    Fmt db    = [] (float v, int) { return String (v, 1) + " dB"; };

    addF ("amount", "Freeze Amount", NR (0.0f, 1.0f, 0.001f),   1.0f,  pct);
    addF ("shift",  "Shift",         NR (-128.0f, 128.0f, 1.0f), 0.0f,  bins);
    addF ("blur",   "Blur",          NR (0.0f, 1.0f, 0.001f),   0.35f, pct);
    addF ("smear",  "Smear",         NR (0.0f, 1.0f, 0.001f),   0.4f,  pct);
    addF ("mix",    "Mix",           NR (0.0f, 1.0f, 0.001f),   0.7f,  pct);
    addF ("gain",   "Gain",          NR (-12.0f, 12.0f, 0.1f),  0.0f,  db);

    layout.add (std::make_unique<AudioParameterChoice> (ParameterID { "mode", 1 }, "Mode",
                                                        StringArray { "Glass", "Cloud", "Metallic" }, 0));
    layout.add (std::make_unique<AudioParameterBool> (ParameterID { "freeze", 1 }, "Freeze", false));
    return layout;
}

//==============================================================================
//  Processor
//==============================================================================
class SpectralProcessor : public AudioProcessor
{
public:
    static constexpr int fftOrder = 11;
    static constexpr int fftSize  = 1 << fftOrder;
    static constexpr int half     = fftSize / 2;
    static constexpr int hopSize  = fftSize / 4;
    static constexpr int numBands = 64;

    SpectralProcessor()
        : AudioProcessor (BusesProperties().withInput  ("Input",  AudioChannelSet::stereo(), true)
                                           .withOutput ("Output", AudioChannelSet::stereo(), true)),
          apvts (*this, nullptr, "STATE", createLayout())
    {
        pAmount = apvts.getRawParameterValue ("amount");
        pShift  = apvts.getRawParameterValue ("shift");
        pBlur   = apvts.getRawParameterValue ("blur");
        pSmear  = apvts.getRawParameterValue ("smear");
        pMix    = apvts.getRawParameterValue ("mix");
        pGain   = apvts.getRawParameterValue ("gain");
        pMode   = apvts.getRawParameterValue ("mode");
        pFreeze = apvts.getRawParameterValue ("freeze");
        for (auto& b : bands) b.store (0.0f);
    }

    //--------------------------------------------------------------------------
    void prepareToPlay (double, int) override
    {
        win.resize (fftSize);
        for (int i = 0; i < fftSize; ++i)
            win[(size_t) i] = 0.5f - 0.5f * std::cos (MathConstants<float>::twoPi * (float) i / (float) fftSize);

        advance.resize (half + 1);
        for (int k = 0; k <= half; ++k)
            advance[(size_t) k] = (float) std::fmod ((double) k * MathConstants<double>::halfPi, MathConstants<double>::twoPi);

        spec.assign (fftSize, {});  spec2.assign (fftSize, {});
        Y.assign (half + 1, {});    Z.assign (half + 1, {});
        mag.assign (half + 1, 0.0f); ph.assign (half + 1, 0.0f);
        mL.assign (half + 1, 0.0f);  mF.assign (half + 1, 0.0f);
        tmp.assign (half + 1, 0.0f); cs.assign (half + 3, 0.0);

        // calibrate inverse FFT scaling empirically (independent of FFT backend)
        {
            std::vector<std::complex<float>> a ((size_t) fftSize), b ((size_t) fftSize), c ((size_t) fftSize);
            a[0] = 1.0f;
            fft.perform (a.data(), b.data(), false);
            fft.perform (b.data(), c.data(), true);
            const float r = c[0].real();
            ifftScale = std::abs (r) > 1.0e-9f ? 1.0f / r : 1.0f;
        }

        for (auto& c : ch) c.init (fftSize, half + 1);
        fzAmt = 0.0f;  dryCur = 1.0f;  wetCur = 0.0f;
        setLatencySamples (fftSize);
        prepared = true;
    }

    void releaseResources() override {}

    bool isBusesLayoutSupported (const BusesLayout& l) const override
    {
        return l.getMainOutputChannelSet() == AudioChannelSet::stereo()
            && l.getMainInputChannelSet()  == AudioChannelSet::stereo();
    }

    //--------------------------------------------------------------------------
    void processBlock (AudioBuffer<float>& buffer, MidiBuffer&) override
    {
        ScopedNoDenormals noDenormals;
        if (! prepared) return;
        const int numCh = jmin (buffer.getNumChannels(), 2);
        const int ns = buffer.getNumSamples();

        curAmount = pAmount->load();
        curShift  = roundToInt (pShift->load());
        curBlur   = pBlur->load();
        curSmear  = pSmear->load();
        curMode   = roundToInt (pMode->load());
        frozen    = pFreeze->load() > 0.5f;

        const float mixT = pMix->load();
        const float dryT = std::cos (mixT * MathConstants<float>::halfPi);
        const float wetT = std::sin (mixT * MathConstants<float>::halfPi) * Decibels::decibelsToGain (pGain->load());

        float* data[2] = { numCh > 0 ? buffer.getWritePointer (0) : nullptr,
                           numCh > 1 ? buffer.getWritePointer (1) : nullptr };
        const int mask = fftSize - 1;

        for (int n = 0; n < ns; ++n)
        {
            dryCur += 0.01f * (dryT - dryCur);
            wetCur += 0.01f * (wetT - wetCur);

            for (int c = 0; c < numCh; ++c)
            {
                auto& s = ch[c];
                const float x = data[c][n];

                const float dry = s.inBuf[(size_t) s.pos];
                const float wet = s.outAcc[(size_t) s.pos];
                s.outAcc[(size_t) s.pos] = 0.0f;
                s.inBuf[(size_t) s.pos] = x;
                s.pos = (s.pos + 1) & mask;

                if (++s.hop >= hopSize)
                {
                    s.hop = 0;
                    processFrame (s, c == 0);
                }

                data[c][n] = dry * dryCur + wet * wetCur;
            }
        }
    }

    //--------------------------------------------------------------------------
    AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }

    const String getName() const override { return "Spectral Freeze"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    bool isMidiEffect() const override { return false; }
    double getTailLengthSeconds() const override { return 2.0; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram (int) override {}
    const String getProgramName (int) override { return {}; }
    void changeProgramName (int, const String&) override {}

    void getStateInformation (MemoryBlock& dest) override
    {
        if (auto xml = apvts.copyState().createXml())
            copyXmlToBinary (*xml, dest);
    }
    void setStateInformation (const void* data, int size) override
    {
        if (auto xml = getXmlFromBinary (data, size))
            if (xml->hasTagName (apvts.state.getType()))
                apvts.replaceState (ValueTree::fromXml (*xml));
    }

    AudioProcessorValueTreeState apvts;
    std::array<std::atomic<float>, numBands> bands {};

private:
    struct Chan
    {
        std::vector<float> inBuf, outAcc, frozenMag, frozenPh, phAcc, magSm;
        int pos = 0, hop = 0;
        bool wasFrozen = false;

        void init (int n, int bins)
        {
            inBuf.assign ((size_t) n, 0.0f);
            outAcc.assign ((size_t) n, 0.0f);
            frozenMag.assign ((size_t) bins, 0.0f);
            frozenPh.assign ((size_t) bins, 0.0f);
            phAcc.assign ((size_t) bins, 0.0f);
            magSm.assign ((size_t) bins, 0.0f);
            pos = hop = 0;
            wasFrozen = false;
        }
    };

    void boxBlur (float* a, int n, int R)
    {
        if (R <= 0) return;
        cs[0] = 0.0;
        for (int i = 0; i < n; ++i) cs[(size_t) i + 1] = cs[(size_t) i] + (double) a[i];
        for (int i = 0; i < n; ++i)
        {
            const int lo = jmax (0, i - R), hi = jmin (n, i + R + 1);
            a[i] = (float) ((cs[(size_t) hi] - cs[(size_t) lo]) / (double) (hi - lo));
        }
    }

    void maxFilter (float* a, int n, int R)
    {
        if (R <= 0) return;
        for (int i = 0; i < n; ++i)
        {
            float m = 0.0f;
            for (int j = jmax (0, i - R); j <= jmin (n - 1, i + R); ++j) m = jmax (m, a[j]);
            tmp[(size_t) i] = m;
        }
        for (int i = 0; i < n; ++i) a[i] = tmp[(size_t) i];
    }

    void blurMag (float* a, int R)
    {
        const int n = half + 1;
        if (R <= 0) return;
        switch (curMode)
        {
            case 0:  boxBlur (a, n, R); boxBlur (a, n, R); break;
            case 1:  R = R * 3 / 2; boxBlur (a, n, R); boxBlur (a, n, R); boxBlur (a, n, R); break;
            default: maxFilter (a, n, jmax (1, R / 2)); boxBlur (a, n, jmax (1, R / 4)); break;
        }
    }

    void processFrame (Chan& s, bool firstChannel)
    {
        const int mask = fftSize - 1;
        const float twoPi = MathConstants<float>::twoPi;

        for (int i = 0; i < fftSize; ++i)
            spec[(size_t) i] = { s.inBuf[(size_t) ((s.pos + i) & mask)] * win[(size_t) i], 0.0f };

        fft.perform (spec.data(), spec2.data(), false);

        for (int k = 0; k <= half; ++k)
        {
            mag[(size_t) k] = std::abs (spec2[(size_t) k]);
            ph[(size_t) k]  = std::arg (spec2[(size_t) k]);
        }

        if (firstChannel)
            fzAmt += 0.5f * ((frozen ? curAmount : 0.0f) - fzAmt);

        if (frozen && ! s.wasFrozen)
        {
            s.frozenMag = mag;
            s.frozenPh = ph;
            s.phAcc = ph;
        }
        s.wasFrozen = frozen;

        const float a = fzAmt;
        const bool fr = a > 0.002f;
        const float coef = jmin (1.0f - curSmear * 0.95f, curMode == 1 ? 0.4f : 1.0f);

        for (int k = 0; k <= half; ++k)
        {
            s.magSm[(size_t) k] += coef * (mag[(size_t) k] - s.magSm[(size_t) k]);
            mL[(size_t) k] = s.magSm[(size_t) k];
            mF[(size_t) k] = s.frozenMag[(size_t) k];
        }

        const int R = roundToInt (curBlur * 48.0f);
        blurMag (mL.data(), R);
        if (fr) blurMag (mF.data(), R);

        for (int k = 0; k <= half; ++k)
        {
            float livePh = ph[(size_t) k];
            if (curMode == 1) livePh += (rng.nextFloat() * 2.0f - 1.0f) * MathConstants<float>::pi * curBlur;
            std::complex<float> y = std::polar (mL[(size_t) k], livePh);

            if (fr)
            {
                float fP;
                if (curMode == 2)
                {
                    s.phAcc[(size_t) k] += advance[(size_t) k];
                    fP = s.phAcc[(size_t) k];
                }
                else if (curMode == 0)
                {
                    s.phAcc[(size_t) k] += advance[(size_t) k] + (rng.nextFloat() - 0.5f) * 0.7f;
                    fP = s.phAcc[(size_t) k];
                }
                else
                    fP = rng.nextFloat() * twoPi;

                if (s.phAcc[(size_t) k] > 1000.0f || s.phAcc[(size_t) k] < -1000.0f)
                    s.phAcc[(size_t) k] = std::fmod (s.phAcc[(size_t) k], twoPi);

                y = y * (1.0f - a) + std::polar (mF[(size_t) k], fP) * a;
            }
            Y[(size_t) k] = y;
        }

        // spectral shift
        for (int k = 0; k <= half; ++k)
        {
            const int src = k - curShift;
            Z[(size_t) k] = (src >= 1 && src < half) ? Y[(size_t) src] : std::complex<float> (0.0f, 0.0f);
        }
        Z[0] = 0.0f;
        Z[(size_t) half] = { Z[(size_t) half].real(), 0.0f };

        // spectrum export for the 3D view
        if (firstChannel)
        {
            for (int b = 0; b < numBands; ++b)
            {
                const int lo = jmax (1, (int) std::pow (1024.0, (double) b / (double) numBands));
                const int hi = jmin (half, jmax (lo + 1, (int) std::pow (1024.0, (double) (b + 1) / (double) numBands)));
                float m = 0.0f;
                for (int k = lo; k < hi; ++k) m = jmax (m, std::abs (Z[(size_t) k]));
                m *= 4.0f / (float) fftSize;
                bands[(size_t) b].store (jmax (m, bands[(size_t) b].load() * 0.7f));
            }
        }

        // hermitian symmetry + inverse
        spec[0] = Z[0];
        spec[(size_t) half] = Z[(size_t) half];
        for (int k = 1; k < half; ++k)
        {
            spec[(size_t) k] = Z[(size_t) k];
            spec[(size_t) (fftSize - k)] = std::conj (Z[(size_t) k]);
        }
        fft.perform (spec.data(), spec2.data(), true);

        const float norm = ifftScale * (1.0f / 1.5f);
        for (int i = 0; i < fftSize; ++i)
            s.outAcc[(size_t) ((s.pos + i) & mask)] += spec2[(size_t) i].real() * win[(size_t) i] * norm;
    }

    std::atomic<float> *pAmount {}, *pShift {}, *pBlur {}, *pSmear {}, *pMix {}, *pGain {}, *pMode {}, *pFreeze {};

    dsp::FFT fft { fftOrder };
    std::vector<float> win, advance, mag, ph, mL, mF, tmp;
    std::vector<double> cs;
    std::vector<std::complex<float>> spec, spec2, Y, Z;
    Chan ch[2];
    Random rng;

    float ifftScale = 1.0f;
    float curAmount = 1.0f, curBlur = 0.0f, curSmear = 0.0f, fzAmt = 0.0f, dryCur = 1.0f, wetCur = 0.0f;
    int curShift = 0, curMode = 0;
    bool frozen = false, prepared = false;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (SpectralProcessor)
};

//==============================================================================
//  Look & feel (pseudo-3D knobs)
//==============================================================================
class SpectralLNF : public LookAndFeel_V4
{
public:
    void drawRotarySlider (Graphics& g, int x, int y, int width, int height, float pos,
                           float startAngle, float endAngle, Slider& s) override
    {
        auto b = Rectangle<float> ((float) x, (float) y, (float) width, (float) height).reduced (4.0f);
        const float radius = jmin (b.getWidth(), b.getHeight()) * 0.5f;
        const auto c = b.getCentre();
        const float angle = startAngle + pos * (endAngle - startAngle);
        const float arcR = radius - 3.0f;
        const Colour c1 = s.findColour (Slider::rotarySliderFillColourId);
        const Colour c2 = s.findColour (Slider::rotarySliderOutlineColourId);

        Path track;
        track.addCentredArc (c.x, c.y, arcR, arcR, 0.0f, startAngle, endAngle, true);
        g.setColour (Colour (0x26ffffff));
        g.strokePath (track, PathStrokeType (4.0f, PathStrokeType::curved, PathStrokeType::rounded));

        if (pos > 0.002f)
        {
            Path v;
            v.addCentredArc (c.x, c.y, arcR, arcR, 0.0f, startAngle, angle, true);
            g.setColour (c1.withAlpha (0.16f));
            g.strokePath (v, PathStrokeType (12.0f, PathStrokeType::curved, PathStrokeType::rounded));
            g.setGradientFill (ColourGradient (c1, c.x - arcR, c.y, c2, c.x + arcR, c.y, false));
            g.strokePath (v, PathStrokeType (4.0f, PathStrokeType::curved, PathStrokeType::rounded));
        }

        const float kr = arcR - 8.0f;

        // soft drop shadow
        for (int i = 4; i >= 1; --i)
        {
            g.setColour (Colours::black.withAlpha (0.10f));
            const float e = (float) i * 2.5f;
            g.fillEllipse (c.x - kr - e, c.y - kr - e + 6.0f, (kr + e) * 2.0f, (kr + e) * 2.0f);
        }

        // bevel ring
        g.setGradientFill (ColourGradient (Colour (0xff8a92d8), c.x - kr * 0.7f, c.y - kr * 0.7f,
                                           Colour (0xff070816), c.x + kr * 0.7f, c.y + kr * 0.7f, false));
        g.fillEllipse (c.x - kr, c.y - kr, kr * 2.0f, kr * 2.0f);

        // dome
        const float dr = kr * 0.86f;
        const float hx = c.x - dr * 0.32f, hy = c.y - dr * 0.38f;
        g.setGradientFill (ColourGradient (Colour (0xff6a73c4), hx, hy, Colour (0xff141838), hx + dr * 1.5f, hy, true));
        g.fillEllipse (c.x - dr, c.y - dr, dr * 2.0f, dr * 2.0f);

        // specular highlight
        g.setGradientFill (ColourGradient (Colours::white.withAlpha (0.45f), hx, hy - dr * 0.1f,
                                           Colours::transparentWhite, hx, hy + dr * 0.55f, false));
        g.fillEllipse (c.x - dr * 0.62f, c.y - dr * 0.9f, dr * 1.1f, dr * 0.7f);

        // glowing pointer
        Path p;
        p.addRoundedRectangle (-2.0f, -dr + 3.0f, 4.0f, dr * 0.42f, 2.0f);
        const auto t = AffineTransform::rotation (angle).translated (c.x, c.y);
        g.setColour (c1.withAlpha (0.35f));
        g.strokePath (p, PathStrokeType (5.0f), t);
        g.setColour (Colours::white);
        g.fillPath (p, t);
    }

    void drawToggleButton (Graphics& g, ToggleButton& btn, bool, bool) override
    {
        auto b = btn.getLocalBounds().toFloat().reduced (4.0f);
        const bool on = btn.getToggleState();
        const Colour ice (0xff8be9ff);

        if (on)
        {
            g.setColour (ice.withAlpha (0.22f));
            g.fillRoundedRectangle (b.expanded (3.0f), b.getHeight() * 0.5f + 3.0f);
            g.setGradientFill (ColourGradient (ice, b.getX(), b.getY(), Colour (0xff7a8bff), b.getRight(), b.getBottom(), false));
        }
        else
            g.setColour (Colour (0x1affffff));

        g.fillRoundedRectangle (b, b.getHeight() * 0.5f);
        g.setColour (on ? Colours::white.withAlpha (0.6f) : Colour (0x33ffffff));
        g.drawRoundedRectangle (b.reduced (0.5f), b.getHeight() * 0.5f, 1.0f);

        const auto ic = Point<float> (b.getX() + b.getHeight() * 0.65f, b.getCentreY());
        g.setColour (on ? Colour (0xff10132b) : Colour (0xffb8c0ff));
        for (int k = 0; k < 3; ++k)
        {
            const float a = (float) k * MathConstants<float>::pi / 3.0f;
            g.drawLine (ic.x - std::cos (a) * 7.0f, ic.y - std::sin (a) * 7.0f,
                        ic.x + std::cos (a) * 7.0f, ic.y + std::sin (a) * 7.0f, 1.6f);
        }

        Font f (FontOptions (14.0f, Font::bold));
        f.setExtraKerningFactor (0.12f);
        g.setFont (f);
        g.drawText ("FREEZE", b.withTrimmedLeft (b.getHeight()), Justification::centred);
    }

    Label* createSliderTextBox (Slider& s) override
    {
        auto* l = LookAndFeel_V4::createSliderTextBox (s);
        l->setFont (Font (FontOptions (12.5f)));
        l->setJustificationType (Justification::centred);
        return l;
    }
};

//==============================================================================
//  Segmented selector bound to a choice parameter
//==============================================================================
class Segmented : public Component
{
public:
    Segmented (RangedAudioParameter& p, StringArray names)
        : items (std::move (names)),
          attach (p, [this] (float v) { selected = jlimit (0, items.size() - 1, roundToInt (v)); repaint(); })
    {
        attach.sendInitialUpdate();
    }

    void paint (Graphics& g) override
    {
        auto b = getLocalBounds().toFloat().reduced (1.0f);
        g.setColour (Colour (0x1affffff));
        g.fillRoundedRectangle (b, b.getHeight() * 0.5f);
        g.setColour (Colour (0x30ffffff));
        g.drawRoundedRectangle (b, b.getHeight() * 0.5f, 1.0f);

        const float sw = b.getWidth() / (float) items.size();
        auto seg = Rectangle<float> (b.getX() + sw * (float) selected, b.getY(), sw, b.getHeight()).reduced (3.0f);
        g.setColour (Colour (0xffb07bff).withAlpha (0.28f));
        g.fillRoundedRectangle (seg.expanded (3.0f), seg.getHeight() * 0.5f + 3.0f);
        g.setGradientFill (ColourGradient (Colour (0xff8be9ff), seg.getX(), seg.getY(),
                                           Colour (0xffb07bff), seg.getRight(), seg.getBottom(), false));
        g.fillRoundedRectangle (seg, seg.getHeight() * 0.5f);

        g.setFont (Font (FontOptions (13.0f, Font::bold)));
        for (int i = 0; i < items.size(); ++i)
        {
            g.setColour (i == selected ? Colour (0xff10132b) : Colour (0xffb8c0ff));
            g.drawText (items[i], Rectangle<float> (b.getX() + sw * (float) i, b.getY(), sw, b.getHeight()),
                        Justification::centred);
        }
    }

    void mouseDown (const MouseEvent& e) override
    {
        const int idx = jlimit (0, items.size() - 1, (int) (e.position.x / ((float) getWidth() / (float) items.size())));
        attach.setValueAsCompleteGesture ((float) idx);
    }

private:
    StringArray items;
    int selected = 0;
    ParameterAttachment attach;
};

//==============================================================================
//  3D spectrum terrain (perspective projection, drag to orbit)
//==============================================================================
class Terrain3D : public Component, private Timer
{
public:
    static constexpr int B = SpectralProcessor::numBands;
    static constexpr int R = 40;

    explicit Terrain3D (SpectralProcessor& p) : proc (p)
    {
        for (auto& r : hist) r.fill (0.0f);
        smooth.fill (0.0f);
        freezeRaw = proc.apvts.getRawParameterValue ("freeze");
        startTimerHz (30);
    }

    void paint (Graphics& g) override
    {
        auto bnd = getLocalBounds().toFloat();
        g.setGradientFill (ColourGradient (Colour (0xcc0b0d26), bnd.getCentreX(), bnd.getY(),
                                           Colour (0xcc1d1044), bnd.getCentreX(), bnd.getBottom(), false));
        g.fillRoundedRectangle (bnd, 18.0f);

        {
            Graphics::ScopedSaveState ss (g);
            Path clip;
            clip.addRoundedRectangle (bnd, 18.0f);
            g.reduceClipRegion (clip);

            // horizon glow
            g.setGradientFill (ColourGradient (Colour (0xff8b6bff).withAlpha (0.20f + 0.15f * frozenGlow),
                                               bnd.getCentreX(), bnd.getY() + bnd.getHeight() * 0.45f,
                                               Colours::transparentBlack,
                                               bnd.getCentreX(), bnd.getY() - 20.0f, true));
            g.fillRect (bnd);

            const float yaw = userYaw + 0.22f * std::sin (t * 0.4f);
            const float cy = std::cos (yaw), sy = std::sin (yaw);
            const float cp = std::cos (pitch), sp = std::sin (pitch);
            const float sc = bnd.getWidth() * 0.36f;
            const Point<float> centre (bnd.getCentreX(), bnd.getY() + bnd.getHeight() * 0.80f);

            auto proj = [&] (float x, float y, float z)
            {
                const float X1 = x * cy + z * sy;
                const float Z1 = -x * sy + z * cy;
                const float Y1 = y * cp + Z1 * sp;
                const float Z2 = Z1 * cp - y * sp;
                const float w = 2.4f / (2.4f + Z2);
                return Point<float> (centre.x + X1 * sc * 1.3f * w, centre.y - Y1 * sc * w);
            };

            // floor outline
            {
                Path fl;
                fl.startNewSubPath (proj (-1, 0, -0.45f));
                fl.lineTo (proj (1, 0, -0.45f));
                fl.lineTo (proj (1, 0, 0.45f));
                fl.lineTo (proj (-1, 0, 0.45f));
                fl.closeSubPath();
                g.setColour (Colour (0x22ffffff));
                g.strokePath (fl, PathStrokeType (1.0f));
            }

            for (int r = R - 1; r >= 0; --r)
            {
                const auto& row = hist[(size_t) ((head - r + R) % R)];
                const float z = -0.45f + 0.9f * (float) r / (float) (R - 1);

                Path top;
                for (int b = 0; b < B; ++b)
                {
                    const float u = (float) b / (float) (B - 1);
                    const float x = -1.0f + 2.0f * u;
                    const float taper = std::sqrt (std::sin (MathConstants<float>::pi * u));
                    const auto p = proj (x, row[(size_t) b] * 0.42f * taper, z);
                    if (b == 0) top.startNewSubPath (p); else top.lineTo (p);
                }

                Path curtain (top);
                curtain.lineTo (proj (1.0f, 0.0f, z));
                curtain.lineTo (proj (-1.0f, 0.0f, z));
                curtain.closeSubPath();
                g.setColour (Colour (0xf20a0c24));
                g.fillPath (curtain);

                const float d = (float) r / (float) (R - 1);
                Colour c = Colour (0xff7cf0ff).interpolatedWith (Colour (0xffb07bff), d);
                c = c.interpolatedWith (Colours::white, 0.45f * frozenGlow * (1.0f - d));
                const float al = 1.0f - 0.8f * d;
                g.setColour (c.withAlpha (al * 0.25f));
                g.strokePath (top, PathStrokeType (4.0f, PathStrokeType::curved, PathStrokeType::rounded));
                g.setColour (c.withAlpha (al));
                g.strokePath (top, PathStrokeType (1.6f, PathStrokeType::curved, PathStrokeType::rounded));
            }
        }

        g.setColour (Colour (0x30ffffff));
        g.drawRoundedRectangle (bnd.reduced (0.5f), 18.0f, 1.0f);

        Font f (FontOptions (10.5f, Font::bold));
        f.setExtraKerningFactor (0.3f);
        g.setFont (f);
        g.setColour (Colour (0x77c8d0ff));
        g.drawText ("3D SPECTRUM  /  DRAG TO ORBIT", getLocalBounds().reduced (16, 10), Justification::topLeft);
    }

    void mouseDown (const MouseEvent& e) override { lastDrag = e.position; }
    void mouseDrag (const MouseEvent& e) override
    {
        const auto d = e.position - lastDrag;
        lastDrag = e.position;
        userYaw += d.x * 0.008f;
        pitch = jlimit (0.15f, 1.15f, pitch + d.y * 0.006f);
    }
    void mouseDoubleClick (const MouseEvent&) override { userYaw = 0.0f; pitch = 0.62f; }

private:
    void timerCallback() override
    {
        t += 0.033f;
        ++tick;
        for (int b = 0; b < B; ++b)
        {
            const float v = proc.bands[(size_t) b].load();
            const float db = 20.0f * std::log10 (v + 1.0e-5f);
            float n = jlimit (0.0f, 1.0f, (db + 84.0f) / 84.0f);
            n = jlimit (0.0f, 1.0f, n + 0.10f * (float) b / (float) B);
            smooth[(size_t) b] += (n > smooth[(size_t) b] ? 0.6f : 0.18f) * (n - smooth[(size_t) b]);
        }
        frozenGlow += 0.1f * ((freezeRaw->load() > 0.5f ? 1.0f : 0.0f) - frozenGlow);

        if ((tick & 1) == 0)
        {
            head = (head + 1) % R;
            hist[(size_t) head] = smooth;
        }
        repaint();
    }

    SpectralProcessor& proc;
    std::atomic<float>* freezeRaw = nullptr;
    std::array<std::array<float, B>, R> hist {};
    std::array<float, B> smooth {};
    int head = 0, tick = 0;
    float t = 0.0f, userYaw = 0.0f, pitch = 0.62f, frozenGlow = 0.0f;
    Point<float> lastDrag;
};

//==============================================================================
//  Editor
//==============================================================================
class SpectralEditor : public AudioProcessorEditor, private Timer
{
public:
    explicit SpectralEditor (SpectralProcessor& p)
        : AudioProcessorEditor (&p), proc (p), terrain (p),
          modeSel (*p.apvts.getParameter ("mode"), StringArray { "Glass", "Cloud", "Metallic" })
    {
        setLookAndFeel (&lnf);

        const Colour cy (0xff6fe7ff), vi (0xff9b7bff), pk (0xffff8fe0), go (0xffffd98a);
        setupKnob (0, "amount", "FREEZE AMT", cy, vi);
        setupKnob (1, "shift",  "SHIFT",      cy, vi);
        setupKnob (2, "blur",   "BLUR",       cy, vi);
        setupKnob (3, "smear",  "SMEAR",      pk, go);
        setupKnob (4, "mix",    "MIX",        pk, go);
        setupKnob (5, "gain",   "GAIN",       pk, go);

        addAndMakeVisible (terrain);
        addAndMakeVisible (modeSel);
        freezeBtn.setClickingTogglesState (true);
        addAndMakeVisible (freezeBtn);
        freezeAtt = std::make_unique<AudioProcessorValueTreeState::ButtonAttachment> (proc.apvts, "freeze", freezeBtn);
        freezeRaw = proc.apvts.getRawParameterValue ("freeze");

        setSize (820, 660);
        startTimerHz (20);
    }

    ~SpectralEditor() override
    {
        stopTimer();
        setLookAndFeel (nullptr);
    }

    void paint (Graphics& g) override
    {
        const auto b = getLocalBounds().toFloat();
        ColourGradient bg (Colour (0xff080a1c), 0.0f, 0.0f, Colour (0xff2a1250), 0.0f, b.getHeight(), false);
        bg.addColour (0.55, Colour (0xff141a40));
        g.setGradientFill (bg);
        g.fillRect (b);

        if (frozenGlow > 0.01f)
        {
            g.setColour (Colour (0xff8be9ff).withAlpha (0.07f * frozenGlow));
            g.fillRect (b);
        }

        Font tf (FontOptions (40.0f, Font::bold));
        tf.setExtraKerningFactor (0.2f);
        g.setFont (tf);
        g.setGradientFill (ColourGradient (Colour (0xff8be9ff), (float) titleArea.getX(), 0.0f,
                                           Colour (0xffb07bff), (float) titleArea.getX() + 300.0f, 0.0f, false));
        g.drawText ("SPECTRAL", titleArea.withHeight (46), Justification::centredLeft);

        Font sf (FontOptions (11.5f, Font::bold));
        sf.setExtraKerningFactor (0.3f);
        g.setFont (sf);
        g.setColour (Colour (0x99c8d0ff));
        g.drawText ("FREEZE  /  BLUR  /  SHIFT   -   VST3", titleArea.withTrimmedTop (44), Justification::centredLeft);

        auto f = panel.toFloat();
        g.setColour (Colour (0x14ffffff));
        g.fillRoundedRectangle (f, 18.0f);
        g.setColour (Colour (0x26ffffff));
        g.drawRoundedRectangle (f.reduced (0.5f), 18.0f, 1.0f);

        g.setFont (sf);
        g.setColour (Colour (0x99c8d0ff));
        g.drawText ("MODE", modeLabel, Justification::centredLeft);
    }

    void resized() override
    {
        auto r = getLocalBounds().reduced (24, 18);
        titleArea = r.removeFromTop (58);
        r.removeFromTop (8);
        terrain.setBounds (r.removeFromTop (262));
        r.removeFromTop (12);
        auto bottom = r.removeFromBottom (64);
        r.removeFromBottom (10);
        panel = r;

        auto inner = panel.reduced (14, 10);
        const int cw = inner.getWidth() / 6;
        for (int i = 0; i < 6; ++i)
        {
            auto cell = inner.removeFromLeft (cw);
            knobs[(size_t) i].label.setBounds (cell.removeFromTop (18));
            knobs[(size_t) i].slider.setBounds (cell);
        }

        modeLabel = Rectangle<int> (bottom.getX() + 6, bottom.getY(), 60, bottom.getHeight());
        modeSel.setBounds (bottom.getX() + 70, bottom.getY() + 12, 340, 40);
        freezeBtn.setBounds (bottom.getRight() - 170, bottom.getY() + 10, 170, 44);
    }

private:
    struct Knob
    {
        Slider slider;
        Label label;
        std::unique_ptr<AudioProcessorValueTreeState::SliderAttachment> att;
    };

    void setupKnob (int idx, const char* paramId, const char* name, Colour c1, Colour c2)
    {
        auto& k = knobs[(size_t) idx];
        k.slider.setSliderStyle (Slider::RotaryHorizontalVerticalDrag);
        k.slider.setTextBoxStyle (Slider::TextBoxBelow, false, 110, 20);
        k.slider.setRotaryParameters (MathConstants<float>::pi * 1.2f, MathConstants<float>::pi * 2.8f, true);
        k.slider.setColour (Slider::rotarySliderFillColourId, c1);
        k.slider.setColour (Slider::rotarySliderOutlineColourId, c2);
        k.slider.setColour (Slider::textBoxTextColourId, Colour (0xffd6dcff));
        k.slider.setColour (Slider::textBoxOutlineColourId, Colours::transparentBlack);
        k.slider.setColour (Slider::textBoxBackgroundColourId, Colours::transparentBlack);
        if (auto* prm = proc.apvts.getParameter (paramId))
            k.slider.setDoubleClickReturnValue (true, prm->convertFrom0to1 (prm->getDefaultValue()));
        addAndMakeVisible (k.slider);

        Font f (FontOptions (11.5f, Font::bold));
        f.setExtraKerningFactor (0.12f);
        k.label.setText (name, dontSendNotification);
        k.label.setJustificationType (Justification::centred);
        k.label.setFont (f);
        k.label.setColour (Label::textColourId, c1.withAlpha (0.95f));
        k.label.setInterceptsMouseClicks (false, false);
        addAndMakeVisible (k.label);

        k.att = std::make_unique<AudioProcessorValueTreeState::SliderAttachment> (proc.apvts, paramId, k.slider);
    }

    void timerCallback() override
    {
        const float old = frozenGlow;
        frozenGlow += 0.2f * ((freezeRaw->load() > 0.5f ? 1.0f : 0.0f) - frozenGlow);
        if (std::abs (old - frozenGlow) > 0.002f) repaint();
    }

    SpectralLNF lnf;
    SpectralProcessor& proc;
    Terrain3D terrain;
    std::array<Knob, 6> knobs;
    Segmented modeSel;
    ToggleButton freezeBtn;
    std::unique_ptr<AudioProcessorValueTreeState::ButtonAttachment> freezeAtt;
    std::atomic<float>* freezeRaw = nullptr;
    Rectangle<int> titleArea, panel, modeLabel;
    float frozenGlow = 0.0f;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (SpectralEditor)
};

AudioProcessorEditor* SpectralProcessor::createEditor() { return new SpectralEditor (*this); }

AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new SpectralProcessor(); }
