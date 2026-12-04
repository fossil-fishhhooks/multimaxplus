#pragma once

#include "quantityevaluator.hpp"

class Ferromagnet;
class Field;
class DemagExtrapolator;

Field evalEffectiveField(const Ferromagnet*);
Field evalEffectiveFieldLocalSlab(const Ferromagnet*);
// Internal RK assembly: only self-demag may be predicted; other terms stay exact.
Field evalEffectiveFieldRk(const Ferromagnet*, bool localOnly, DemagExtrapolator*);
FM_FieldQuantity effectiveFieldQuantity(const Ferromagnet*);
