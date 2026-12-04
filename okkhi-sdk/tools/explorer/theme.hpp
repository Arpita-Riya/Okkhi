// okkhi Explorer theme: hot pink accents on a dark neutral base.
//
// Pink is for chrome, selection, focus and overlays only. Data (depth) keeps
// a perceptual colormap (turbo) so values stay readable.
#ifndef OKKHI_EXPLORER__THEME_HPP_
#define OKKHI_EXPLORER__THEME_HPP_

#include "imgui.h"

namespace okkhi_theme
{

// Palette (sRGB, 0..1). HOT_PINK = #FF69B4, DEEP = #FF1493.
inline constexpr ImVec4 kHotPink{1.000f, 0.412f, 0.706f, 1.0f};
inline constexpr ImVec4 kDeepPink{1.000f, 0.078f, 0.576f, 1.0f};
inline constexpr ImVec4 kPinkDim{0.620f, 0.180f, 0.400f, 1.0f};
inline constexpr ImVec4 kPinkFaint{0.300f, 0.090f, 0.200f, 1.0f};
inline constexpr ImVec4 kBg{0.070f, 0.060f, 0.075f, 1.0f};
inline constexpr ImVec4 kPanel{0.105f, 0.090f, 0.110f, 1.0f};
inline constexpr ImVec4 kFrame{0.160f, 0.130f, 0.165f, 1.0f};
inline constexpr ImVec4 kText{0.960f, 0.930f, 0.950f, 1.0f};
inline constexpr ImVec4 kTextDim{0.620f, 0.560f, 0.600f, 1.0f};
inline constexpr ImVec4 kOk{0.400f, 0.900f, 0.550f, 1.0f};
inline constexpr ImVec4 kWarn{1.000f, 0.750f, 0.250f, 1.0f};
inline constexpr ImVec4 kErr{1.000f, 0.330f, 0.330f, 1.0f};

inline ImU32 u32(const ImVec4 & c, float a = 1.0f)
{
  return ImGui::ColorConvertFloat4ToU32(ImVec4(c.x, c.y, c.z, c.w * a));
}

inline void apply()
{
  ImGuiStyle & s = ImGui::GetStyle();
  s.WindowRounding = 6.0f;
  s.ChildRounding = 6.0f;
  s.FrameRounding = 4.0f;
  s.GrabRounding = 4.0f;
  s.PopupRounding = 4.0f;
  s.TabRounding = 4.0f;
  s.ScrollbarRounding = 6.0f;
  s.WindowBorderSize = 0.0f;
  s.FrameBorderSize = 0.0f;
  s.WindowPadding = ImVec2(10, 10);
  s.FramePadding = ImVec2(8, 4);
  s.ItemSpacing = ImVec2(8, 6);

  ImVec4 * c = s.Colors;
  c[ImGuiCol_Text] = kText;
  c[ImGuiCol_TextDisabled] = kTextDim;
  c[ImGuiCol_WindowBg] = kBg;
  c[ImGuiCol_ChildBg] = kPanel;
  c[ImGuiCol_PopupBg] = kPanel;
  c[ImGuiCol_Border] = kPinkFaint;
  c[ImGuiCol_FrameBg] = kFrame;
  c[ImGuiCol_FrameBgHovered] = kPinkFaint;
  c[ImGuiCol_FrameBgActive] = kPinkDim;
  c[ImGuiCol_TitleBg] = kPanel;
  c[ImGuiCol_TitleBgActive] = kPinkFaint;
  c[ImGuiCol_MenuBarBg] = kPanel;
  c[ImGuiCol_ScrollbarBg] = kBg;
  c[ImGuiCol_ScrollbarGrab] = kPinkFaint;
  c[ImGuiCol_ScrollbarGrabHovered] = kPinkDim;
  c[ImGuiCol_ScrollbarGrabActive] = kHotPink;
  c[ImGuiCol_CheckMark] = kHotPink;
  c[ImGuiCol_SliderGrab] = kHotPink;
  c[ImGuiCol_SliderGrabActive] = kDeepPink;
  c[ImGuiCol_Button] = kPinkFaint;
  c[ImGuiCol_ButtonHovered] = kPinkDim;
  c[ImGuiCol_ButtonActive] = kDeepPink;
  c[ImGuiCol_Header] = kPinkFaint;
  c[ImGuiCol_HeaderHovered] = kPinkDim;
  c[ImGuiCol_HeaderActive] = kDeepPink;
  c[ImGuiCol_Separator] = kPinkFaint;
  c[ImGuiCol_SeparatorHovered] = kPinkDim;
  c[ImGuiCol_SeparatorActive] = kHotPink;
  c[ImGuiCol_ResizeGrip] = kPinkFaint;
  c[ImGuiCol_ResizeGripHovered] = kPinkDim;
  c[ImGuiCol_ResizeGripActive] = kHotPink;
  c[ImGuiCol_Tab] = kPanel;
  c[ImGuiCol_TabHovered] = kPinkDim;
  c[ImGuiCol_TabSelected] = kPinkDim;
  c[ImGuiCol_TabSelectedOverline] = kHotPink;
  c[ImGuiCol_TabDimmed] = kPanel;
  c[ImGuiCol_TabDimmedSelected] = kPinkFaint;
  c[ImGuiCol_PlotLines] = kHotPink;
  c[ImGuiCol_PlotLinesHovered] = kDeepPink;
  c[ImGuiCol_PlotHistogram] = kHotPink;
  c[ImGuiCol_PlotHistogramHovered] = kDeepPink;
  c[ImGuiCol_TextSelectedBg] = kPinkDim;
  c[ImGuiCol_NavHighlight] = kHotPink;
}

}  // namespace okkhi_theme

#endif  // OKKHI_EXPLORER__THEME_HPP_
