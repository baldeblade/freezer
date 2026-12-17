cmake_minimum_required(VERSION 3.22)

set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
set(CMAKE_OSX_DEPLOYMENT_TARGET "10.15" CACHE STRING "")

project(SpectralFreeze VERSION 1.0.0)

include(FetchContent)
FetchContent_Declare(
    JUCE
    GIT_REPOSITORY https://github.com/juce-framework/JUCE.git
    GIT_TAG        8.0.4
    GIT_SHALLOW    ON
)
FetchContent_MakeAvailable(JUCE)

juce_add_plugin(SpectralFreeze
    COMPANY_NAME             "Shimmer Labs"
    PRODUCT_NAME             "Spectral Freeze"
    PLUGIN_NAME              "Spectral Freeze"
    PLUGIN_MANUFACTURER_CODE Shlb
    PLUGIN_CODE              Spfz
    FORMATS                  VST3
    VST3_CATEGORIES          Fx
    IS_SYNTH                 FALSE
    NEEDS_MIDI_INPUT         FALSE
    NEEDS_MIDI_OUTPUT        FALSE
    COPY_PLUGIN_AFTER_BUILD  FALSE)

target_sources(SpectralFreeze PRIVATE Plugin.cpp)
target_compile_features(SpectralFreeze PRIVATE cxx_std_17)

target_compile_definitions(SpectralFreeze PUBLIC
    JUCE_WEB_BROWSER=0
    JUCE_USE_CURL=0
    JUCE_VST3_CAN_REPLACE_VST2=0)

target_link_libraries(SpectralFreeze
    PRIVATE
        juce::juce_audio_utils
        juce::juce_dsp
    PUBLIC
        juce::juce_recommended_config_flags)
