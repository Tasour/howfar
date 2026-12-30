import Toybox.Lang;
import Toybox.Time;
import Toybox.Time.Gregorian;

// Cutoffs pasted into settings from the race plan:
//   Name|HH:MM;Name|+H:MM;...
// HH:MM is a local clock time (hours 24 and up mean after midnight, 25:30 = 1:30 am).
// +H:MM is relative to the start of the activity (the watch timer).
// Names are matched like course points: case-insensitive, prefix of at least 3 characters.
(:full)
class CutoffPlan {
    const MAX_ENTRIES = 32;

    hidden var _names as Array<String> = [] as Array<String>;
    hidden var _minutes as Array<Number> = [] as Array<Number>;
    hidden var _relative as Array<Boolean> = [] as Array<Boolean>;

    function initialize(text as String) {
        parse(text);
    }

    function isLoaded() as Boolean {
        return _names.size() > 0;
    }

    function size() as Number {
        return _names.size();
    }

    // Index of the cutoff for a point name, or null when this point has no cutoff
    function find(name as String?) as Number? {
        if (name == null) {
            return null;
        }
        for (var i = 0; i < _names.size(); i++) {
            if (WpUtil.namesMatch(_names[i], name)) {
                return i;
            }
        }
        return null;
    }

    function minutesAt(i as Number) as Number {
        return _minutes[i];
    }

    function isRelativeAt(i as Number) as Boolean {
        return _relative[i];
    }

    // Local clock seconds since 1970 of a cutoff, from the activity start (seconds since 1970)
    function targetEpoch(i as Number, startEpoch as Number) as Number {
        var mins = _minutes[i];
        if (_relative[i]) {
            return startEpoch + mins * 60;
        }
        // Absolute clock time: put it on the start's local day, unless it is earlier in the day
        // (a race that crosses midnight) or written with hours >= 24.
        var info = Gregorian.info(new Time.Moment(startEpoch), Time.FORMAT_SHORT);
        var secOfDay = (info.hour as Number) * 3600 + (info.min as Number) * 60 + (info.sec as Number);
        var dayStart = startEpoch - secOfDay;
        var days = mins / 1440;
        var tod = (mins % 1440) * 60;
        var target = dayStart + days * 86400 + tod;
        if (days == 0 && tod < secOfDay) {
            target += 86400;
        }
        return target;
    }

    hidden function parse(text as String) as Void {
        var rest = text;
        while (rest.length() > 0 && _names.size() < MAX_ENTRIES) {
            var semi = rest.find(";");
            if (semi == null) {
                parseEntry(trim(rest));
                return;
            }
            parseEntry(trim(rest.substring(0, semi as Number)));
            rest = rest.substring(semi as Number + 1, rest.length());
        }
    }

    hidden function parseEntry(entry as String) as Void {
        if (entry.length() == 0) {
            return;
        }
        var bar = entry.find("|");
        if (bar == null) {
            return;
        }
        var name = trim(entry.substring(0, bar));
        var value = trim(entry.substring(bar + 1, entry.length()));
        if (name.length() > 0 && name.substring(0, 1).equals("+")) {
            name = trim(name.substring(1, name.length()));
        }
        if (name.length() == 0 || value.length() == 0) {
            return;
        }
        var relative = false;
        if (value.substring(0, 1).equals("+")) {
            relative = true;
            value = value.substring(1, value.length());
        }
        var colon = value.find(":");
        if (colon == null || colon == 0) {
            return;
        }
        var hourPart = value.substring(0, colon);
        var minPart = value.substring(colon + 1, value.length());
        var hour = hourPart.toNumber();
        var minute = minPart.toNumber();
        if (hour == null || minute == null || hour < 0 || hour > 47 || minute < 0 || minute > 59) {
            return;
        }
        _names.add(name);
        _minutes.add((hour as Number) * 60 + (minute as Number));
        _relative.add(relative);
    }

    hidden function trim(s as String) as String {
        var a = 0;
        var b = s.length();
        while (a < b && isSpace(s.substring(a, a + 1))) {
            a++;
        }
        while (b > a && isSpace(s.substring(b - 1, b))) {
            b--;
        }
        return s.substring(a, b);
    }

    hidden function isSpace(c as String) as Boolean {
        return c.equals(" ") || c.equals("\t") || c.equals("\n") || c.equals("\r");
    }
}
