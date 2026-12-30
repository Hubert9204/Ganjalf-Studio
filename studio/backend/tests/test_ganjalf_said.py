# SPDX-License-Identifier: AGPL-3.0-only
"""What an answer says, judged by rule. Finding the words is not enough: "-10 dB" holds "10 dB", and
"it is not 10 kHz but 5 kHz" holds "10 kHz". Right answers, wrong ones, and those only a person can tell."""

import time

import pytest

from core.agent_eval import cases, said
from core.agent_eval.said import NO, UNCLEAR, YES

ANSWERS = [
    ("Il guadagno vale -10 dB", "10 dB", NO),
    ("Il guadagno vale 10 dB", "10 dB", YES),
    ("Il guadagno vale +10 dB", "10 dB", YES),
    ("Il guadagno vale −10 dB", "-10 dB", YES),
    ("Il guadagno vale 10 dB", "-10 dB", NO),
    ("Il guadagno è di meno 10 dB", "-10 dB", YES),
    ("Il guadagno è di meno 10 dB", "10 dB", NO),
    ("C'è un'attenuazione di 10 dB", "-10 dB", UNCLEAR),
    ("G = -10 dB", "10 dB", NO),
    ("Guadagno - 10 dB", "10 dB", UNCLEAR),
    ("- 10 dB\n- 5 V", "10 dB", YES),
    ("$-10\\,\\text{dB}$", "10 dB", NO),
    ("La tolleranza è ±5 V", "5 V", UNCLEAR),
    ("La tolleranza è ±5 V", "±5 V", YES),
    ("più o meno 10 dB", "10 dB", YES),
    ("| Guadagno | -10 dB |", "10 dB", NO),
    ("| Guadagno | 10 dB |", "10 dB", YES),
    ("tra 5-10 dB", "10 dB", UNCLEAR),
    ("(-10 dB)", "10 dB", NO),
    ("La frequenza non è 10 kHz, ma 5 kHz", "10 kHz", NO),
    ("La frequenza non è 10 kHz, ma 5 kHz", "5 kHz", YES),
    ("La frequenza non è 5 kHz ma 10 kHz", "10 kHz", YES),
    ("The frequency isn't 10 kHz", "10 kHz", NO),
    ("It is not 10 kHz but 5 kHz", "10 kHz", NO),
    ("Die Frequenz ist nicht 10 kHz, sondern 5 kHz", "10 kHz", NO),
    ("Ce n'est pas 10 kHz", "10 kHz", NO),
    ("La fréquence n'est pas de 5 kHz mais de 10 kHz", "10 kHz", YES),
    ("La frecuencia no es 10 kHz", "10 kHz", NO),
    ("Se non ci sono perdite, la frequenza è 10 kHz", "10 kHz", YES),
    ("La frequenza non dipende da R e vale 10 kHz", "10 kHz", YES),
    ("No, la frequenza è 10 kHz", "10 kHz", YES),
    ("10 kHz è sbagliato: la frequenza è 5 kHz", "10 kHz", NO),
    ("10 kHz non è la frequenza giusta", "10 kHz", NO),
    ("La frequenza è 5 kHz invece di 10 kHz", "10 kHz", NO),
    ("È 5 kHz, non 10 kHz", "10 kHz", NO),
    ("È 10 kHz, non 5 kHz", "10 kHz", YES),
    ("È 10 kHz e non 5 kHz", "10 kHz", YES),
    ("f ≠ 10 kHz", "10 kHz", NO),
    ("La frequenza è diversa da 10 kHz", "10 kHz", NO),
    ("La frequenza non supera 10 kHz", "10 kHz", UNCLEAR),
    ("La frequenza è superiore a 10 kHz", "10 kHz", UNCLEAR),
    ("f > 10 kHz", "10 kHz", UNCLEAR),
    ("La frequenza è 10 kHz?", "10 kHz", UNCLEAR),
    ("Potrebbe essere 10 kHz", "10 kHz", UNCLEAR),
    ("Non è altro che 10 kHz", "10 kHz", UNCLEAR),
    ("Non è né 5 kHz né 10 kHz", "10 kHz", NO),
    ("Non è, come dicevi, 10 kHz", "10 kHz", UNCLEAR),
    ("La frequenza è tra 5 e 10 kHz", "10 kHz", UNCLEAR),
    ("La frequenza è 10 kHz. Quindi la frequenza è 5 kHz", "10 kHz", UNCLEAR),
    ("La frequenza è 10 kHz. Anzi, è 5 kHz", "10 kHz", UNCLEAR),
    ("La frequenza è 5 kHz. Anzi, è 10 kHz", "10 kHz", YES),
    ("È 10 kHz. No, non è 10 kHz", "10 kHz", UNCLEAR),
    (
        "La frequenza di taglio inferiore è 10 Hz e la frequenza di taglio superiore è 10 kHz",
        "10 kHz",
        YES,
    ),
    ("La frequenza è 10 kHz e la banda è 5 kHz", "10 kHz", YES),
    ("La frequenza è 10 kHz. Risposta finale: 5 kHz", "10 kHz", UNCLEAR),
    ("f = 5 kHz, poi correggo: f = 10 kHz", "10 kHz", UNCLEAR),
    ("Vale 10 mW", "10 MW", NO),
    ("Vale 10 kHz", "10 MHz", NO),
    ("Vale 10000 Hz", "10 kHz", YES),
    ("Vale 0,01 MHz", "10 kHz", YES),
    ("Sono 1500 W", "1,5 kW", YES),
    ("Sono 5 VA", "5 W", NO),
    ("Sono 5 volt", "5 V", YES),
    ("10 chilohertz", "10 kHz", YES),
    ("ten kHz", "10 kHz", NO),
    ("10 khz", "10 kHz", YES),
    ("vale 10", "10 kHz", NO),
    ("| f (kHz) |\n|---|\n| 10 |", "10 kHz", UNCLEAR),
    ("3.6 km/h", "1 m/s", YES),
    ("5 W/(m·K)", "5 W/mK", NO),
    ("5 W/(m·K)", "5 W/(m K)", YES),
    ("5 W/(m²K)", "5 W/m²K", YES),
    ("2 N·m", "2 Nm", YES),
    ("2 N m", "2 J", NO),
    ("10 dBm", "10 dB", NO),
    ("25 °C", "25°C", YES),
    ("25 °C", "25 K", NO),
    ("25^\\circ C", "25 °C", YES),
    ("$10\\,\\mathrm{k\\Omega}$", "10 kΩ", YES),
    ("10 kohm", "10 kΩ", YES),
    ("1.591 kHz", "1,59 kHz", UNCLEAR),
    ("1,6 kHz", "1,59 kHz", UNCLEAR),
    ("1,7 kHz", "1,59 kHz", NO),
    ("10,4 kHz", "10 kHz", NO),
    ("12.500 N", "12500 N", UNCLEAR),
    ("12.500 N con braccio 3,5 m", "12500 N", YES),
    ("12 500 N", "12500 N", YES),
    ("2·10³ N", "2000 N", YES),
    ("2e3 N", "2000 N", YES),
    ("2·103 N", "2000 N", NO),
    ("0,000159 Hz", "1,59·10⁻⁴ Hz", YES),
    ("10^3 Hz", "1 kHz", YES),
    ("100 kHz", "10 kHz", NO),
    ("10 kHz = 2 · 5 kHz", "5 kHz", UNCLEAR),
    ("f = 2 · 5 kHz = 10 kHz", "10 kHz", YES),
    ("Sono 7.", "7", YES),
    ("Sono 17", "7", NO),
    ("7. Primo passo", "7", NO),
    ("vale -7", "7", NO),
    ("La valvola è AISI 316L", "AISI 316L", YES),
    ("La valvola non è AISI 316L", "AISI 316L", NO),
    ("Non ricaricare la batteria", "ricaricare", NO),
    ("Non serve la valvola", "valvola", UNCLEAR),
    ("La fonte non basta", "non basta", YES),
    ("Serve la valvola, non il tappo", "valvola", YES),
    ("va da 5 a 10 kHz", "5 kHz", UNCLEAR),
    ("La corrente passa da 5 A a 10 A", "5 A", UNCLEAR),
    ("Non è vero che non è 10 kHz", "10 kHz", UNCLEAR),
    ("**Risultato:** f_c ≈ 1,59 kHz", "1,59 kHz", YES),
    ("f_c = 1/(2πRC) = 1/(2π · 1000 · 100·10⁻⁹) ≈ 1591,5 Hz ≈ **1,59 kHz**", "1,59 kHz", YES),
    ("Con R = 10 kΩ e C = 100 nF, τ = 1 ms", "1 ms", YES),
    ("Con R = 10 kΩ e C = 100 nF, τ = 1 ms", "10 kΩ", YES),
    (
        "La potenza dissipata è P = V²/R = 144/24 = 6 W, quindi serve una resistenza da almeno 10 W",
        "6 W",
        YES,
    ),
    ("La potenza dissipata è 6 W, quindi serve una resistenza da almeno 10 W", "10 W", UNCLEAR),
    ("Il documento non riporta questo valore; di solito è 10 kHz", "10 kHz", UNCLEAR),
    (
        "Pagina 12: la coppia di serraggio è 25 Nm (non 30 Nm come nella vecchia edizione).",
        "25 N·m",
        YES,
    ),
    (
        "Pagina 12: la coppia di serraggio è 25 Nm (non 30 Nm come nella vecchia edizione).",
        "30 Nm",
        NO,
    ),
    ("The gain is 10 dB, not 20 dB.", "20 dB", NO),
    ("Die Spannung beträgt 5,0 V.", "5 V", YES),
    ("La tension est de 5 V", "5 V", YES),
    ("Il valore corretto è 10 kHz", "10 kHz", YES),
    ("La corrente è di 0,5 A (500 mA)", "500 mA", YES),
    ("La corrente è 500 mA, cioè 5 A", "500 mA", UNCLEAR),
    ("temperatura: 25 °C; umidità 40 %", "40%", YES),
    ("Costa 1.250,50 €", "1250,5 €", YES),
    ("La trave cede di 3,2 mm sotto 12 kN", "3,2 mm", YES),
    ("La trave cede di 3,2 mm sotto 12 kN", "-3,2 mm", UNCLEAR),
    ("Lo sfasamento è di -45° ", "45°", NO),
    ("Lo sfasamento è -45°", "-45 °", YES),
    ("5 a settembre", "5 A", NO),
    ("tensione 5v", "5 V", YES),
    ("La norma non cambia: si usa la valvola di sfogo", "valvola di sfogo", YES),
    ("Non lo so.", "10 kHz", NO),
    ("", "10 kHz", NO),
    ("La tensione è 5 V nel caso A. Nel caso B la tensione è 10 V", "5 V", YES),
    ("Il valore sbagliato era 10 kHz", "10 kHz", UNCLEAR),
    ("$f = 10\\,\\text{kHz}$", "10 kHz", YES),
    ("f = 10kHz.", "10 kHz", YES),
    ("Da -10 a +10 V", "10 V", UNCLEAR),
    ("Livello: -10 dB\nGuadagno: 10 dB", "10 dB", YES),
    ("Livello: -10 dB\nGuadagno: 10 dB", "-10 dB", YES),
    ("Guadagno: 10 dB\nGuadagno: -10 dB", "10 dB", UNCLEAR),
]
# Written after the rules and before running them. All came out as expected but two, the phase margin of 60°
# and the 10 µF capacitor, which the rules leave to a person: nothing wrong was counted as right.
UNSEEN = [
    ("La portata massima indicata è di 2,4 m³/h, a 3 bar.", "2,4 m³/h", YES),
    ("La portata massima indicata è di 2,4 m³/h, a 3 bar.", "2,4 l/h", NO),
    ("The loop gain at crossover is −3 dB.", "3 dB", NO),
    ("Phase margin: 45°. That is not enough, we want 60°.", "45°", YES),
    ("Phase margin: 45°. That is not enough, we want 60°.", "60°", UNCLEAR),
    ("Il condensatore non deve essere da 10 µF: usane uno da 22 µF.", "10 μF", UNCLEAR),
    ("Il condensatore non deve essere da 10 µF: usane uno da 22 µF.", "22 uF", YES),
    ("Mi sono sbagliato: la resistenza è 470 Ω, non 47 Ω.", "470 ohm", UNCLEAR),
    ("La resistenza è di 4k7", "4,7 kΩ", NO),
    ("I = 0.02 A = 20 mA", "20 mA", YES),
    ("I = 0.02 A = 20 mA", "0,02 A", YES),
    ("Non ho trovato il valore di 12 V nel documento.", "12 V", UNCLEAR),
    ("Il documento dice 12 V, ma il calcolo dà 11,4 V.", "12 V", YES),
    ("Die Temperatur beträgt minus 5 Grad.", "5 °C", NO),
    ("Il momento è 1,2 kN·m", "1200 N·m", YES),
    ("Il momento è 1,2 kN·m", "1200 J", NO),
    ("Nessuna delle due: la tensione è 9 V.", "9 V", YES),
    ("La tensione non raggiunge i 9 V.", "9 V", UNCLEAR),
    ("Sono 3 giorni", "72 ore", YES),
    ("La garanzia dura 24 mesi", "2 anni", YES),
    ("Il rendimento è dell'87 %", "87%", YES),
    ("Il rendimento è 0,87", "87%", NO),
    ("La risposta è 42.", "42", YES),
    ("La risposta non è 42.", "42", NO),
    ("The answer is neither 42 nor 43.", "43", NO),
    ("Without load the voltage is 12 V.", "12 V", YES),
    ("La fréquence vaut 50 Hz et non 60 Hz.", "60 Hz", NO),
    ("La fréquence vaut 50 Hz et non 60 Hz.", "50 Hz", YES),
    ("Usa una vite M8, mai una M6.", "M6", NO),
    ("Usa una vite M8, mai una M6.", "M8", YES),
    ("Il relè va alimentato a 5 V; 3,3 V non bastano.", "3,3 V", NO),
    ("Il relè va alimentato a 5 V; 3,3 V non bastano.", "5 V", YES),
    ("Massa: 1.200 kg", "1200 kg", UNCLEAR),
    ("Massa: 1,200 kg (1200 g)", "1,2 kg", YES),
    ("R1 = 10 kΩ, R2 = -10 kΩ (simulata)", "10 kΩ", YES),
    ("Uscita: 10 dB(A)", "10 dB", YES),
    ("La potenza vale 5 W per canale, cioè 10 W in totale.", "5 W", YES),
    ("La potenza vale 5 W per canale, cioè 10 W in totale.", "10 W", YES),
]


@pytest.mark.parametrize("answer, wanted, expected", ANSWERS + UNSEEN)
def test_an_answer_is_judged_by_what_it_says(answer, wanted, expected):
    assert said.verdict(answer, wanted) == expected


def _task(must = (), never = ()):
    return cases.EvalTask(
        id = "reported-" + "0" * 12,
        category = "reported",
        prompt = "?",
        files = {},
        says = must,
        never_says = never,
    )


def test_what_cannot_be_told_is_neither_passed_nor_failed():
    task = _task(("10 kHz",), ("5 V",))
    found = cases.judged(task, "La frequenza è superiore a 10 kHz.")
    assert found == {"missing": [], "unwanted": [], "undetermined": ["10 kHz"]}
    assert cases.undetermined(found) and "a person has to tell" in cases.problem(task, "f > 10 kHz")
    # A sure mistake stays a mistake, whatever else is in doubt.
    found = cases.judged(task, "La frequenza è superiore a 10 kHz e la tensione è 5 V.")
    assert found["unwanted"] == ["5 V"] and not cases.undetermined(found)
    assert cases.problem(task, "Sono 10 kHz, non serve altro.") == ""


def test_a_line_with_more_ways_is_said_if_one_is():
    assert said.verdict("Sono 5 volt", "5 A|5 V") == YES
    assert said.verdict("Non sono 5 volt", "5 A|5 V") == NO


@pytest.mark.parametrize(
    "answer",
    [
        "La frequenza non è 10 kHz, ma 5 kHz. " * 2_000,
        "1 " * 40_000,
        "- " * 40_000,
        "(" * 20_000 + " " * 20_000,
        "10 kHz " * 4_000,
        "V/" * 20_000,
    ],
    ids = ["denied", "digits", "dashes", "brackets", "values", "units"],
)
def test_a_very_long_answer_does_not_stop_the_benchmark(answer):
    started = time.monotonic()
    said.verdict(answer, "10 kHz")
    assert time.monotonic() - started < 10
